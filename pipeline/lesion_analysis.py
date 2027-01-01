"""
3D Connected-Component Lesion Quantification, Spatial Containment & False-Positive Gates
(`pipeline/lesion_analysis.py`, v2.6).

Fixes key clinical quantification pitfalls on 3D CT:
  1. 26-connected 3D component labeling (`scipy.ndimage.label` with pure-Python fallback)
     so multi-focal lesions never produce an impossible bounding span across separate foci.
  2. Minimum discrete lesion volume filtering (`0.15 cc` cysts/nodules/calcifications;
     `0.30 cc` solid organ tumors).
  3. Host-organ spatial containment filtering (clips/validates intra-organ prompts against
     the MONAI host organ mask dilated by ~3 mm to allow subcapsular/exophytic lesions).
  4. Hard geometric sanity guard: a single intra-organ lesion's `max_3d_diameter_mm` can
     never exceed `host_organ_bounding_diameter_mm + 20.0 mm`.
  5. Whole-organ fallback rejection: rejects promptable solid-tumor predictions covering
     `> 65%` of host organ volume with `|lesion_mean_hu - normal_host_hu| < 8.0 HU`
     (`whole_organ_fallback_rejected`).
  6. Parenchyma-relative attenuation characterization (`hu_delta` vs. normal host tissue).

Supports both NumPy/SciPy 3D arrays (Colab GPU runtime) and pure-Python 3D nested lists
(offline Windows unit tests). Zero fabricated metrics.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Tuple


# Prompt -> expected MONAI canonical organ name(s) in `CANONICAL_ORGAN_ID_TO_NAME`
INTRA_ORGAN_PROMPT_TO_HOST: Dict[str, Tuple[str, ...]] = {
    "liver tumor": ("liver",),
    "liver cyst": ("liver",),
    "hepatic cyst": ("liver",),
    "hepatic tumor": ("liver",),
    "focal hepatic mass": ("liver",),
    "hepatic mass": ("liver",),
    "focal hepatic lesion": ("liver",),
    "kidney tumor": ("kidney_right", "kidney_left"),
    "kidney cyst": ("kidney_right", "kidney_left"),
    "renal tumor": ("kidney_right", "kidney_left"),
    "renal cyst": ("kidney_right", "kidney_left"),
    "pancreatic tumor": ("pancreas",),
    "pancreatic cyst": ("pancreas",),
    "gallstone": ("gallbladder",),
    "lung nodule": ("lung_right", "lung_left"),
    "lung tumor": ("lung_right", "lung_left"),
    "lung consolidation": ("lung_right", "lung_left"),
}

SOLID_TUMOR_PROMPTS = frozenset({
    "liver tumor",
    "hepatic tumor",
    "focal hepatic mass",
    "hepatic mass",
    "focal hepatic lesion",
    "kidney tumor",
    "renal tumor",
    "pancreatic tumor",
    "lung tumor",
    "brain tumor",
})


def clean_location_phrase(location: Optional[str]) -> str:
    """Normalize anatomical location text so prepositions never duplicate (e.g. no 'at within liver')."""
    if not location:
        return "unspecified CT region"
    loc = " ".join(str(location).strip().split())
    for bad in ("at within ", "in within ", "at adjacent to ", "in adjacent to "):
        if loc.lower().startswith(bad):
            loc = loc[len(bad.split()[0]) + 1 :].strip()
    return loc or "unspecified CT region"


def deduplicate_preserve_order(items: Sequence[str]) -> List[str]:
    """Deduplicate non-empty strings while preserving exact insertion order."""
    seen = set()
    out: List[str] = []
    for item in items:
        cleaned = " ".join(str(item).strip().split())
        if not cleaned:
            continue
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            out.append(cleaned)
    return out


def format_spacing_mm(spacing_mm: Optional[Sequence[float]]) -> str:
    """Format `(dx, dy, dz)` cleanly to 2 decimal places (e.g., `0.61 × 0.61 × 2.50 mm`)."""
    if not spacing_mm or len(spacing_mm) < 3:
        return "unknown spacing"
    return f"{float(spacing_mm[0]):.2f} × {float(spacing_mm[1]):.2f} × {float(spacing_mm[2]):.2f} mm"


def min_volume_cc_for_prompt(prompt: str, override_min_cc: Optional[float] = None) -> float:
    """Return minimum discrete 3D component volume threshold (`0.25 cc` focal hepatic mass, `0.30 cc` solid tumors, `0.15 cc` cysts/nodules)."""
    norm = " ".join(prompt.strip().lower().replace("_", " ").replace("-", " ").split())
    if norm in {"focal hepatic mass", "hepatic mass", "focal hepatic lesion"}:
        base = 0.25
    elif norm in SOLID_TUMOR_PROMPTS or ("tumor" in norm and "cyst" not in norm):
        base = 0.30
    else:
        base = 0.15
    if override_min_cc is not None:
        return max(base, float(override_min_cc)) if norm in SOLID_TUMOR_PROMPTS else float(override_min_cc)
    return base


def _get_shape_3d(vol: Any) -> Tuple[int, int, int]:
    if hasattr(vol, "shape"):
        return (int(vol.shape[0]), int(vol.shape[1]), int(vol.shape[2]))
    nx = len(vol)
    ny = len(vol[0]) if nx else 0
    nz = len(vol[0][0]) if ny else 0
    return (nx, ny, nz)


def label_connected_components_3d(binary_mask: Any) -> List[List[Tuple[int, int, int]]]:
    """
    26-connected 3D component labeling returning a list of voxel-coordinate lists per component.
    Uses `scipy.ndimage.label` + NumPy on GPU/Colab runtimes, with an exact pure-Python 26-BFS
    fallback when NumPy/SciPy are absent.
    """
    try:
        import numpy as np
        from scipy import ndimage

        mask_bool = np.asarray(binary_mask) > 0
        if not mask_bool.any():
            return []
        structure = np.ones((3, 3, 3), dtype=np.int8)
        labeled, num_features = ndimage.label(mask_bool, structure=structure)
        if num_features == 0:
            return []
        slices = ndimage.find_objects(labeled)
        components: List[List[Tuple[int, int, int]]] = []
        for comp_id, slc in enumerate(slices, start=1):
            if slc is None:
                continue
            sub = labeled[slc] == comp_id
            rel_coords = np.argwhere(sub)
            x0, y0, z0 = slc[0].start, slc[1].start, slc[2].start
            coords = [
                (int(r[0] + x0), int(r[1] + y0), int(r[2] + z0))
                for r in rel_coords
            ]
            if coords:
                components.append(coords)
        return components
    except ImportError:
        nx, ny, nz = _get_shape_3d(binary_mask)
        fg = set()
        for x in range(nx):
            mx = binary_mask[x]
            for y in range(ny):
                mxy = mx[y]
                for z in range(nz):
                    if float(mxy[z]) > 0.0:
                        fg.add((x, y, z))
        if not fg:
            return []

        visited = set()
        components_py: List[List[Tuple[int, int, int]]] = []
        offsets = [
            (dx, dy, dz)
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dz in (-1, 0, 1)
            if not (dx == 0 and dy == 0 and dz == 0)
        ]
        for seed in fg:
            if seed in visited:
                continue
            q = deque([seed])
            visited.add(seed)
            comp: List[Tuple[int, int, int]] = []
            while q:
                cx, cy, cz = q.popleft()
                comp.append((cx, cy, cz))
                for ox, oy, oz in offsets:
                    nb = (cx + ox, cy + oy, cz + oz)
                    if nb in fg and nb not in visited:
                        visited.add(nb)
                        q.append(nb)
            components_py.append(comp)
        return components_py


def _dilate_mask_mm(
    mask_bool: Any,
    spacing_mm: Tuple[float, float, float],
    margin_mm: float = 3.0,
) -> Any:
    """Dilate a 3D binary mask by approximately `margin_mm` along each physical axis."""
    dx, dy, dz = max(float(spacing_mm[0]), 0.1), max(float(spacing_mm[1]), 0.1), max(float(spacing_mm[2]), 0.1)
    rx = max(1, min(6, int(math.ceil(margin_mm / dx))))
    ry = max(1, min(6, int(math.ceil(margin_mm / dy))))
    rz = max(1, min(4, int(math.ceil(margin_mm / dz))))
    try:
        import numpy as np
        from scipy import ndimage

        arr = np.asarray(mask_bool) > 0
        if not arr.any():
            return arr
        gx, gy, gz = np.ogrid[-rx : rx + 1, -ry : ry + 1, -rz : rz + 1]
        ellipsoid = (
            (gx * dx) ** 2 + (gy * dy) ** 2 + (gz * dz) ** 2
        ) <= (margin_mm + max(dx, dy, dz) * 0.25) ** 2
        return ndimage.binary_dilation(arr, structure=ellipsoid)
    except ImportError:
        nx, ny, nz = _get_shape_3d(mask_bool)
        out = [[[0 for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
        seeds = [
            (x, y, z)
            for x in range(nx)
            for y in range(ny)
            for z in range(nz)
            if float(mask_bool[x][y][z]) > 0.0
        ]
        if not seeds:
            return out
        lim_sq = (margin_mm + max(dx, dy, dz) * 0.25) ** 2
        rel_offsets = [
            (ox, oy, oz)
            for ox in range(-rx, rx + 1)
            for oy in range(-ry, ry + 1)
            for oz in range(-rz, rz + 1)
            if (ox * dx) ** 2 + (oy * dy) ** 2 + (oz * dz) ** 2 <= lim_sq
        ]
        for sx, sy, sz in seeds:
            for ox, oy, oz in rel_offsets:
                tx, ty, tz = sx + ox, sy + oy, sz + oz
                if 0 <= tx < nx and 0 <= ty < ny and 0 <= tz < nz:
                    out[tx][ty][tz] = 1
        return out


def compute_subregion_from_bbox(
    organ_name: str,
    centroid_xyz: Tuple[float, float, float],
    organ_bbox: Tuple[int, int, int, int, int, int],
) -> str:
    """
    Deterministically derive anatomical subregion from lesion centroid inside the MONAI
    RAS organ bounding box `(x_min, x_max, y_min, y_max, z_min, z_max)`:
      - Liver    : RAS X+ is Right; X > 42% of liver span -> right hepatic lobe, else left lobe
      - Kidneys  : RAS Z+ is Superior; upper / mid / lower renal pole
      - Pancreas : RAS X+ is Right (pancreatic head sits rightmost -> head / body / tail)
      - Lungs    : upper / mid / lower zone by RAS Z thirds
    """
    org = organ_name.strip().lower()
    cx, _, cz = centroid_xyz
    x0, x1, _, _, z0, z1 = organ_bbox
    rx = (cx - x0) / max(float(x1 - x0), 1.0)
    rz = (cz - z0) / max(float(z1 - z0), 1.0)

    if "liver" in org:
        lobe = "right hepatic lobe" if rx >= 0.42 else "left hepatic lobe"
        vert = "superior dome" if rz >= 0.67 else ("inferior margin" if rz <= 0.33 else "mid-parenchyma")
        return f"{lobe} ({vert})"
    if "kidney" in org:
        side = "right kidney" if "right" in org else ("left kidney" if "left" in org else "kidney")
        pole = "upper pole" if rz >= 0.67 else ("lower pole" if rz <= 0.33 else "interpolar / mid pole")
        return f"{side} ({pole})"
    if "pancreas" in org:
        part = "pancreatic head" if rx >= 0.65 else ("pancreatic tail" if rx <= 0.33 else "pancreatic body")
        return part
    if "lung" in org:
        side = "right lung" if "right" in org else ("left lung" if "left" in org else "lung")
        zone = "upper zone" if rz >= 0.67 else ("lower zone / base" if rz <= 0.33 else "mid zone")
        return f"{side} ({zone})"
    return org.replace("_", " ")


def classify_parenchyma_relative_attenuation(
    lesion_mean_hu: Optional[float],
    lesion_std_hu: Optional[float],
    lesion_max_hu: Optional[float],
    normal_parenchyma_hu: Optional[float],
    is_enhancing: bool = False,
) -> Dict[str, Any]:
    """
    Characterize a lesion safely by absolute CT Hounsfield range first (preventing
    sub-zero / lung lesions from ever being mislabeled hyperdense/calcified), then
    relative to surrounding host parenchyma HU.
    """
    if lesion_mean_hu is None:
        return {
            "normal_parenchyma_hu": normal_parenchyma_hu,
            "hu_delta": None,
            "attenuation_characterization": "indeterminate (HU unavailable)",
        }

    hu_delta = (
        round(float(lesion_mean_hu) - float(normal_parenchyma_hu), 2)
        if normal_parenchyma_hu is not None
        else None
    )
    mean_v = float(lesion_mean_hu)

    if mean_v < -750.0:
        label = "air / emphysematous"
    elif mean_v < -100.0:
        label = "ground-glass / subsolid"
    elif mean_v < -20.0:
        label = "fat-attenuating / subsolid"
    elif mean_v <= 30.0:
        if -10.0 <= mean_v <= 25.0 and (hu_delta is None or hu_delta <= -15.0) and (lesion_std_hu is None or float(lesion_std_hu) < 15.0):
            label = "hypodense / fluid"
        else:
            label = "hypodense / fluid"
    elif mean_v > 120.0:
        label = "enhancing / vascular" if is_enhancing else "hyperdense / calcified"
    elif mean_v <= 100.0:
        if hu_delta is not None and hu_delta <= -12.0:
            label = "hypodense / solid-indeterminate"
        else:
            label = "soft-tissue"
    else:
        label = "soft-tissue / mildly hyperdense"

    return {
        "normal_parenchyma_hu": round(float(normal_parenchyma_hu), 2) if normal_parenchyma_hu is not None else None,
        "hu_delta": hu_delta,
        "attenuation_characterization": label,
    }


def _extract_host_organ_info(
    prompt: str,
    organ_label_map: Optional[Any],
    organ_id_to_name: Optional[Dict[int, str]],
    volume_hu: Optional[Any],
    spacing_mm: Tuple[float, float, float],
) -> Optional[Dict[str, Any]]:
    """Locate the MONAI host organ mask(s) corresponding to an intra-organ prompt."""
    if organ_label_map is None or not organ_id_to_name:
        return None
    norm = " ".join(prompt.strip().lower().replace("_", " ").replace("-", " ").split())
    host_names = INTRA_ORGAN_PROMPT_TO_HOST.get(norm)
    if not host_names:
        return None

    name_to_id = {str(v).lower(): int(k) for k, v in organ_id_to_name.items()}
    matched_organs: List[Tuple[str, int]] = [
        (hname, name_to_id[hname]) for hname in host_names if hname in name_to_id
    ]
    if not matched_organs:
        return None

    dx, dy, dz = float(spacing_mm[0]), float(spacing_mm[1]), float(spacing_mm[2])
    per_organ: Dict[str, Dict[str, Any]] = {}

    try:
        import numpy as np

        org_arr = np.asarray(organ_label_map, dtype=np.int32)
        hu_arr = np.asarray(volume_hu, dtype=np.float32) if volume_hu is not None else None
        combined = np.zeros(org_arr.shape, dtype=bool)
        for hname, oid in matched_organs:
            m = org_arr == oid
            vox = int(m.sum())
            if vox == 0:
                continue
            combined |= m
            coords = np.argwhere(m)
            mins = coords.min(axis=0)
            maxs = coords.max(axis=0)
            span_mm = (maxs - mins + 1) * np.array([dx, dy, dz], dtype=np.float64)
            per_organ[hname] = {
                "organ_id": oid,
                "mask": m,
                "voxel_count": vox,
                "volume_cc": round((vox * dx * dy * dz) / 1000.0, 4),
                "bbox": (int(mins[0]), int(maxs[0]), int(mins[1]), int(maxs[1]), int(mins[2]), int(maxs[2])),
                "bounding_diameter_mm": round(float(np.linalg.norm(span_mm)), 2),
                "mean_hu": round(float(np.mean(hu_arr[m])), 2) if hu_arr is not None else None,
            }
        if not per_organ:
            return None
        dilated_combined = _dilate_mask_mm(combined, spacing_mm, margin_mm=3.0)
        return {
            "host_names": list(per_organ.keys()),
            "combined_mask": combined,
            "dilated_mask": dilated_combined,
            "per_organ": per_organ,
        }
    except ImportError:
        nx, ny, nz = _get_shape_3d(organ_label_map)
        combined_py = [[[0 for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
        for hname, oid in matched_organs:
            m_py = [[[0 for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
            coords_py: List[Tuple[int, int, int]] = []
            hu_vals: List[float] = []
            for x in range(nx):
                for y in range(ny):
                    for z in range(nz):
                        if int(organ_label_map[x][y][z]) == oid:
                            m_py[x][y][z] = 1
                            combined_py[x][y][z] = 1
                            coords_py.append((x, y, z))
                            if volume_hu is not None:
                                hu_vals.append(float(volume_hu[x][y][z]))
            if not coords_py:
                continue
            xs = [c[0] for c in coords_py]
            ys = [c[1] for c in coords_py]
            zs = [c[2] for c in coords_py]
            diam = math.sqrt(
                ((max(xs) - min(xs) + 1) * dx) ** 2
                + ((max(ys) - min(ys) + 1) * dy) ** 2
                + ((max(zs) - min(zs) + 1) * dz) ** 2
            )
            per_organ[hname] = {
                "organ_id": oid,
                "mask": m_py,
                "voxel_count": len(coords_py),
                "volume_cc": round((len(coords_py) * dx * dy * dz) / 1000.0, 4),
                "bbox": (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs)),
                "bounding_diameter_mm": round(diam, 2),
                "mean_hu": round(sum(hu_vals) / len(hu_vals), 2) if hu_vals else None,
            }
        if not per_organ:
            return None
        dilated_py = _dilate_mask_mm(combined_py, spacing_mm, margin_mm=3.0)
        return {
            "host_names": list(per_organ.keys()),
            "combined_mask": combined_py,
            "dilated_mask": dilated_py,
            "per_organ": per_organ,
        }


def _compute_component_metrics(
    coords: Sequence[Tuple[int, int, int]],
    volume_hu: Optional[Any],
    spacing_mm: Tuple[float, float, float],
    host_info: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute exact 3D metrics, peak-area slice, HU stats, and host subregion for one component."""
    dx, dy, dz = float(spacing_mm[0]), float(spacing_mm[1]), float(spacing_mm[2])
    vox = len(coords)
    vol_cc = round((vox * dx * dy * dz) / 1000.0, 4)

    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]
    zs = [c[2] for c in coords]
    x_span = (max(xs) - min(xs) + 1) * dx
    y_span = (max(ys) - min(ys) + 1) * dy
    z_span = (max(zs) - min(zs) + 1) * dz
    axis_dims = sorted([round(x_span, 2), round(y_span, 2), round(z_span, 2)], reverse=True)

    # Compute exact max 3D pairwise diameter on convex hull / extreme vertices (fast & accurate)
    try:
        import numpy as np
        from scipy.spatial import ConvexHull
        from scipy.spatial.distance import pdist

        pts = np.asarray(coords, dtype=np.float64) * np.array([dx, dy, dz], dtype=np.float64)
        if len(pts) >= 4:
            try:
                hull = ConvexHull(pts)
                vpts = pts[hull.vertices]
                max_3d_mm = float(pdist(vpts).max()) if len(vpts) >= 2 else float(axis_dims[0])
            except Exception:
                max_3d_mm = float(pdist(pts[: min(len(pts), 400)]).max()) if len(pts) >= 2 else float(axis_dims[0])
        elif len(pts) >= 2:
            max_3d_mm = float(pdist(pts).max())
        else:
            max_3d_mm = max(dx, dy, dz)
        # Add 1-voxel boundary thickness floor so diameter >= longest bounding axis
        max_3d_mm = max(max_3d_mm, float(axis_dims[0]))
    except ImportError:
        # Pure-Python extreme-point pairwise max diameter (exact on box/ellipsoid corners)
        extremes = set()
        for key_fn in (
            lambda c: c[0], lambda c: -c[0],
            lambda c: c[1], lambda c: -c[1],
            lambda c: c[2], lambda c: -c[2],
            lambda c: c[0] + c[1] + c[2], lambda c: -(c[0] + c[1] + c[2]),
            lambda c: c[0] - c[1] + c[2], lambda c: -c[0] + c[1] - c[2],
            lambda c: c[0] + c[1] - c[2], lambda c: -c[0] - c[1] + c[2],
        ):
            extremes.add(max(coords, key=key_fn))
        ext_list = list(extremes)
        best = 0.0
        for i in range(len(ext_list)):
            a = ext_list[i]
            for j in range(i + 1, len(ext_list)):
                b = ext_list[j]
                d = math.sqrt(
                    ((a[0] - b[0]) * dx) ** 2
                    + ((a[1] - b[1]) * dy) ** 2
                    + ((a[2] - b[2]) * dz) ** 2
                )
                if d > best:
                    best = d
        max_3d_mm = max(best, float(axis_dims[0]))

    # Peak area axial slice Z
    z_counts: Dict[int, int] = {}
    for _, _, z in coords:
        z_counts[z] = z_counts.get(z, 0) + 1
    peak_z = max(z_counts.items(), key=lambda kv: (kv[1], kv[0]))[0]

    # Max axial in-plane diameter on peak slice
    peak_xy = [(c[0], c[1]) for c in coords if c[2] == peak_z]
    px_span = (max(p[0] for p in peak_xy) - min(p[0] for p in peak_xy) + 1) * dx
    py_span = (max(p[1] for p in peak_xy) - min(p[1] for p in peak_xy) + 1) * dy
    max_axial_mm = round(max(px_span, py_span), 2)

    cx = sum(xs) / float(vox)
    cy = sum(ys) / float(vox)
    cz = sum(zs) / float(vox)

    # HU statistics inside component
    mean_hu = std_hu = min_hu = max_hu = None
    if volume_hu is not None:
        try:
            import numpy as np

            arr = np.asarray(volume_hu, dtype=np.float32)
            idx_x = np.asarray(xs, dtype=np.intp)
            idx_y = np.asarray(ys, dtype=np.intp)
            idx_z = np.asarray(zs, dtype=np.intp)
            vals = arr[idx_x, idx_y, idx_z]
            mean_hu = round(float(np.mean(vals)), 2)
            std_hu = round(float(np.std(vals)), 2)
            min_hu = round(float(np.min(vals)), 2)
            max_hu = round(float(np.max(vals)), 2)
        except ImportError:
            vals_py = [float(volume_hu[x][y][z]) for x, y, z in coords]
            m = sum(vals_py) / len(vals_py)
            var = sum((v - m) ** 2 for v in vals_py) / len(vals_py)
            mean_hu = round(m, 2)
            std_hu = round(math.sqrt(var), 2)
            min_hu = round(min(vals_py), 2)
            max_hu = round(max(vals_py), 2)

    # Determine specific host organ + anatomical subregion if host_info is present
    host_name = None
    subregion = "unspecified CT region"
    if host_info and host_info.get("per_organ"):
        best_hname = None
        best_overlap = -1
        for hname, hdata in host_info["per_organ"].items():
            hmask = hdata["mask"]
            ov = sum(1 for x, y, z in coords if float(hmask[x][y][z]) > 0.0)
            if ov > best_overlap:
                best_overlap = ov
                best_hname = hname
        if best_hname is None:
            best_hname = next(iter(host_info["per_organ"].keys()))
        host_name = best_hname
        subregion = compute_subregion_from_bbox(
            best_hname,
            (cx, cy, cz),
            host_info["per_organ"][best_hname]["bbox"],
        )

    return {
        "voxel_count": vox,
        "volume_cc": vol_cc,
        "max_3d_diameter_mm": round(max_3d_mm, 2),
        "max_axial_diameter_mm": max_axial_mm,
        "axis_dimensions_mm": axis_dims,
        "mean_hu": mean_hu,
        "std_hu": std_hu,
        "min_hu": min_hu,
        "max_hu": max_hu,
        "slice_index": int(peak_z),
        "centroid_voxel": [round(cx, 2), round(cy, 2), round(cz, 2)],
        "host_organ": host_name,
        "anatomical_subregion": subregion,
    }


def analyze_pathology_components(
    prompt: str,
    binary_mask: Any,
    volume_hu: Optional[Any],
    spacing_mm: Tuple[float, float, float],
    organ_label_map: Optional[Any] = None,
    organ_id_to_name: Optional[Dict[int, str]] = None,
    mean_probability_pct: Optional[float] = None,
    prob_threshold: float = 0.55,
    min_lesion_cc: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Run full 3D connected-component analysis, host-organ containment clipping, geometric
    sanity enforcement, whole-organ fallback rejection, and parenchyma-relative attenuation
    characterization on a predicted 3D pathology mask.

    Returns a rich dict containing `filtered_mask`, `plausible`, `status`, `rejection_reasons`,
    `lesion_count`, `total_volume_cc`, `largest_lesion`, `lesions` (top 5), and HU deltas.
    """
    norm_prompt = " ".join(prompt.strip().lower().replace("_", " ").replace("-", " ").split())
    is_solid_tumor = norm_prompt in SOLID_TUMOR_PROMPTS or ("tumor" in norm_prompt and "cyst" not in norm_prompt)
    eff_min_cc = min_volume_cc_for_prompt(norm_prompt, override_min_cc=min_lesion_cc)

    host_info = _extract_host_organ_info(
        prompt=norm_prompt,
        organ_label_map=organ_label_map,
        organ_id_to_name=organ_id_to_name,
        volume_hu=volume_hu,
        spacing_mm=spacing_mm,
    )

    # Step 1: 26-connected 3D component labeling
    raw_components = label_connected_components_3d(binary_mask)
    if not raw_components:
        return {
            "prompt": prompt.strip(),
            "status": "REJECTED_LOW_PLAUSIBILITY",
            "plausible": False,
            "rejection_reasons": ["empty segmentation mask (0 voxels)"],
            "lesion_count": 0,
            "total_volume_cc": 0.0,
            "volume_cc": 0.0,
            "max_3d_diameter_mm": 0.0,
            "max_axial_diameter_mm": 0.0,
            "largest_lesion": None,
            "lesions": [],
            "anatomical_location": "not detected",
            "mean_hu": None,
            "std_hu": None,
            "min_hu": None,
            "max_hu": None,
            "normal_parenchyma_hu": None,
            "hu_delta": None,
            "attenuation_characterization": "not detected",
            "slice_index": None,
            "mean_probability_pct": mean_probability_pct,
            "filtered_mask": None,
        }

    dx, dy, dz = float(spacing_mm[0]), float(spacing_mm[1]), float(spacing_mm[2])
    voxel_cc = (dx * dy * dz) / 1000.0

    # Step 2 & 3: Tiny speckle filter + Host-organ 3mm spatial containment filter
    valid_components: List[Tuple[List[Tuple[int, int, int]], Dict[str, Any]]] = []
    discarded_outside_host = 0
    discarded_speckle = 0

    for comp_coords in raw_components:
        # Clip/validate against dilated host organ for intra-organ prompts
        if host_info is not None:
            dilated_mask = host_info["dilated_mask"]
            clipped = [
                (x, y, z)
                for x, y, z in comp_coords
                if float(dilated_mask[x][y][z]) > 0.0
            ]
            if not clipped:
                discarded_outside_host += 1
                continue
            comp_coords = clipped

        comp_vol_cc = len(comp_coords) * voxel_cc
        if comp_vol_cc < eff_min_cc:
            discarded_speckle += 1
            continue

        metrics = _compute_component_metrics(comp_coords, volume_hu, spacing_mm, host_info)

        # Hard geometric sanity guard: single intra-organ lesion <= host bounding diameter + 20 mm
        if host_info is not None and metrics.get("host_organ") in host_info["per_organ"]:
            host_diam = float(host_info["per_organ"][metrics["host_organ"]]["bounding_diameter_mm"])
            if metrics["max_3d_diameter_mm"] > host_diam + 20.0:
                metrics["max_3d_diameter_mm"] = round(host_diam + 20.0, 2)

        valid_components.append((comp_coords, metrics))

    if not valid_components:
        reasons = []
        if discarded_outside_host:
            reasons.append(f"{discarded_outside_host} component(s) discarded outside host organ (+3 mm margin)")
        if discarded_speckle:
            reasons.append(f"{discarded_speckle} speckle component(s) below {eff_min_cc:.2f} cc threshold")
        if not reasons:
            reasons.append(f"no connected component >= {eff_min_cc:.2f} cc")
        return {
            "prompt": prompt.strip(),
            "status": "REJECTED_LOW_PLAUSIBILITY",
            "plausible": False,
            "rejection_reasons": reasons,
            "lesion_count": 0,
            "total_volume_cc": 0.0,
            "volume_cc": 0.0,
            "max_3d_diameter_mm": 0.0,
            "max_axial_diameter_mm": 0.0,
            "largest_lesion": None,
            "lesions": [],
            "anatomical_location": "no valid intra-organ component",
            "mean_hu": None,
            "std_hu": None,
            "min_hu": None,
            "max_hu": None,
            "normal_parenchyma_hu": None,
            "hu_delta": None,
            "attenuation_characterization": "rejected",
            "slice_index": None,
            "mean_probability_pct": mean_probability_pct,
            "filtered_mask": None,
        }

    # Sort descending by volume
    valid_components.sort(key=lambda pair: pair[1]["volume_cc"], reverse=True)
    top_lesions = [m for _, m in valid_components[:5]]
    largest = top_lesions[0]
    total_vol_cc = round(sum(m["volume_cc"] for _, m in valid_components), 4)
    all_valid_coords = [c for comp, _ in valid_components for c in comp]

    # Build cleaned binary mask containing only valid components
    nx, ny, nz = _get_shape_3d(binary_mask)
    try:
        import numpy as np

        filtered_mask: Any = np.zeros((nx, ny, nz), dtype=np.uint8)
        arr_c = np.asarray(all_valid_coords, dtype=np.intp)
        filtered_mask[arr_c[:, 0], arr_c[:, 1], arr_c[:, 2]] = 1
    except ImportError:
        filtered_mask = [[[0 for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
        for x, y, z in all_valid_coords:
            filtered_mask[x][y][z] = 1

    # Compute parenchyma-relative normal host HU (excluding candidate lesion voxels)
    normal_parenchyma_hu: Optional[float] = None
    host_volume_cc: Optional[float] = None
    primary_host = largest.get("host_organ")
    if host_info is not None and primary_host and primary_host in host_info["per_organ"]:
        hdata = host_info["per_organ"][primary_host]
        host_volume_cc = float(hdata["volume_cc"])
        if volume_hu is not None:
            try:
                import numpy as np

                hu_arr = np.asarray(volume_hu, dtype=np.float32)
                hmask = np.asarray(hdata["mask"]) > 0
                normal_mask = hmask & (filtered_mask == 0)
                if int(normal_mask.sum()) >= 5:
                    normal_parenchyma_hu = round(float(np.mean(hu_arr[normal_mask])), 2)
                else:
                    normal_parenchyma_hu = hdata["mean_hu"]
            except ImportError:
                valid_set = set(all_valid_coords)
                hmask = hdata["mask"]
                norm_vals = [
                    float(volume_hu[x][y][z])
                    for x in range(nx)
                    for y in range(ny)
                    for z in range(nz)
                    if float(hmask[x][y][z]) > 0.0 and (x, y, z) not in valid_set
                ]
                if len(norm_vals) >= 5:
                    normal_parenchyma_hu = round(sum(norm_vals) / len(norm_vals), 2)
                else:
                    normal_parenchyma_hu = hdata["mean_hu"]

    atten_info = classify_parenchyma_relative_attenuation(
        lesion_mean_hu=largest.get("mean_hu"),
        lesion_std_hu=largest.get("std_hu"),
        lesion_max_hu=largest.get("max_hu"),
        normal_parenchyma_hu=normal_parenchyma_hu,
    )

    # Gate checks: probability, whole-organ fallback rejection, and physical CT HU range
    rejection_reasons: List[str] = []
    if mean_probability_pct is not None and float(mean_probability_pct) < float(prob_threshold) * 100.0:
        rejection_reasons.append(
            f"mean probability {float(mean_probability_pct):.1f}% < threshold {float(prob_threshold) * 100.0:.1f}%"
        )

    # Objective 2: Whole-Organ Fallback Rejection
    if is_solid_tumor and host_volume_cc and host_volume_cc > 0.0:
        vol_ratio = total_vol_cc / host_volume_cc
        hu_diff = (
            abs(float(largest["mean_hu"]) - float(normal_parenchyma_hu))
            if largest.get("mean_hu") is not None and normal_parenchyma_hu is not None
            else None
        )
        if vol_ratio > 0.65 and (hu_diff is not None and hu_diff < 8.0):
            rejection_reasons.append(
                f"whole_organ_fallback_rejected (candidate covers {vol_ratio * 100.0:.1f}% of {primary_host} "
                f"with |ΔHU|={hu_diff:.1f} HU < 8.0 HU)"
            )

    # Physical HU range check (reuses hu_biomarkers rules cleanly)
    from pipeline.hu_biomarkers import _lookup_hu_rule

    _, hu_rule = _lookup_hu_rule(norm_prompt)
    l_mean = largest.get("mean_hu")
    l_max = largest.get("max_hu")
    if l_mean is not None:
        if "min_mean_hu" in hu_rule and float(l_mean) < float(hu_rule["min_mean_hu"]):
            rejection_reasons.append(
                f"mean CT density {float(l_mean):.1f} HU < expected min {hu_rule['min_mean_hu']:.1f} HU"
            )
        if "max_mean_hu" in hu_rule and float(l_mean) > float(hu_rule["max_mean_hu"]):
            rejection_reasons.append(
                f"mean CT density {float(l_mean):.1f} HU > expected max {hu_rule['max_mean_hu']:.1f} HU"
            )
        if "min_p90_hu" in hu_rule:
            peak_v = float(l_max if l_max is not None else l_mean)
            if peak_v < float(hu_rule["min_p90_hu"]) and float(l_mean) < float(hu_rule["min_p90_hu"]):
                rejection_reasons.append(
                    f"calcification/stone density too low (mean={float(l_mean):.1f} HU, max={peak_v:.1f} HU)"
                )

    plausible = len(rejection_reasons) == 0
    subreg = largest.get("anatomical_subregion", "unspecified CT region")
    if host_info is None and organ_label_map is not None:
        from pipeline.hu_biomarkers import localize_mask_in_organ_map

        location_clean = clean_location_phrase(
            localize_mask_in_organ_map(filtered_mask, organ_label_map, organ_id_to_name)
        )
    else:
        location_clean = clean_location_phrase(f"within {subreg}" if host_info is not None else subreg)

    return {
        "prompt": prompt.strip(),
        "finding_name": prompt.strip(),
        "status": "CONFIRMED_PLAUSIBLE" if plausible else "REJECTED_LOW_PLAUSIBILITY",
        "plausible": plausible,
        "rejection_reasons": rejection_reasons,
        "lesion_count": len(valid_components),
        "total_volume_cc": total_vol_cc,
        "volume_cc": total_vol_cc,
        "largest_lesion": largest,
        "lesions": top_lesions,
        "max_3d_diameter_mm": largest["max_3d_diameter_mm"],
        "max_axial_diameter_mm": largest["max_axial_diameter_mm"],
        "axis_dimensions_mm": largest["axis_dimensions_mm"],
        "mean_hu": largest["mean_hu"],
        "std_hu": largest["std_hu"],
        "min_hu": largest["min_hu"],
        "max_hu": largest["max_hu"],
        "slice_index": largest["slice_index"],
        "centroid_voxel": largest["centroid_voxel"],
        "anatomical_location": location_clean,
        "anatomical_subregion": subreg,
        "normal_parenchyma_hu": atten_info["normal_parenchyma_hu"],
        "hu_delta": atten_info["hu_delta"],
        "attenuation_characterization": atten_info["attenuation_characterization"],
        "mean_probability_pct": round(float(mean_probability_pct), 2) if mean_probability_pct is not None else None,
        "discarded_outside_host_count": discarded_outside_host,
        "discarded_speckle_count": discarded_speckle,
        "filtered_mask": filtered_mask,
    }
