"""
Multi-Plane & Peak-Lesion Visual Slice Extraction (`pipeline/visualize.py`).

What this module generates inside each run output directory:
  1. Preserves core inspection artifacts:
       - `key_slices.png` (3-plane axial/coronal/sagittal montage at organ centroid
         with red organ contour + amber/gold pathology contour when present)
       - `axial_slice.png`, `coronal_slice.png`, `sagittal_slice.png` (clean grayscale
         unannotated planes for MedGemma 1.5 4B visual reasoning)
  2. Multi-level organ slices (up to 3 informative axial planes across the organ):
       - `organ_superior.png` (upper 25% of organ Z extent)
       - `organ_mid.png`      (organ centroid Z plane, shared with `axial_slice.png`)
       - `organ_inferior.png` (lower 75% of organ Z extent)
  3. Dedicated Peak-Lesion Slices (whenever `--pathology-prompt` detects a lesion):
       - `pathology_axial.png` (clean unannotated axial slice at lesion centroid)
       - `pathology_key_slices.png` (3-plane montage centered on the lesion centroid
         with high-contrast amber/gold lesion boundary contour for radiologist review)
  4. Returns `medgemma_input_slices` (3 to 5 clean, unannotated PNG paths) covering
     superior/mid/inferior organ context + peak-lesion plane so MedGemma never misses
     off-center findings while staying well within 15 GB T4 VRAM.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def orient_slice_radiological(slice_2d: Any, plane: str) -> Any:
    """
    Orient a 2D slice extracted from a canonical RAS `(X, Y, Z)` CT volume into standard
    radiological viewing orientation:
      - `axial`   (`vol[:, :, iz]`, axes `(X: L->R, Y: P->A)`):
          rot90 CCW (Anterior top, Posterior bottom) + horizontal flip (`fliplr`) so
          **Patient's Right (`+X`) appears on viewer's Left** and **Patient's Left (`-X`) on viewer's Right**.
      - `coronal` (`vol[:, iy, :]`, axes `(X: L->R, Z: I->S)`):
          rot90 CCW (Superior top, Inferior bottom) + horizontal flip (`fliplr`) so
          **Patient's Right (`+X`) appears on viewer's Left** and **Patient's Left (`-X`) on viewer's Right**.
      - `sagittal` (`vol[ix, :, :]`, axes `(Y: P->A, Z: I->S)`):
          rot90 CCW only (Superior top, Inferior bottom; no horizontal flip).

    Supports both NumPy 2D arrays and pure-Python nested 2D lists.
    """
    plane_norm = str(plane or "").strip().lower()
    if plane_norm not in {"axial", "coronal", "sagittal"}:
        raise ValueError(f"Unsupported CT viewing plane: {plane!r}. Expected axial, coronal, or sagittal.")

    flip_horizontal = plane_norm in {"axial", "coronal"}

    try:
        import numpy as np

        arr = np.asarray(slice_2d)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D slice for radiological orientation, got shape {arr.shape}.")
        rotated = np.rot90(arr)
        return np.fliplr(rotated) if flip_horizontal else rotated
    except ImportError:
        rows = len(slice_2d)
        cols = len(slice_2d[0]) if rows > 0 else 0
        if rows == 0 or cols == 0:
            return []
        if flip_horizontal:
            return [
                [slice_2d[rows - 1 - j][cols - 1 - i] for j in range(rows)]
                for i in range(cols)
            ]
        return [
            [slice_2d[j][cols - 1 - i] for j in range(rows)]
            for i in range(cols)
        ]


def overlay_rl_markers(image: Any, margin: int = 8) -> Any:
    """
    Overlay subtle radiological orientation markers onto an RGB Pillow image:
      - `R` on viewer's Left  (patient's Right)
      - `L` on viewer's Right (patient's Left)
    Placed vertically centered near the left/right edges with soft semi-transparent
    typography and a subtle dark drop shadow so anatomy is never obscured.
    """
    from PIL import Image, ImageDraw, ImageFont

    base = image.convert("RGBA")
    w, h = base.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    font_size = max(12, min(20, int(round(min(w, h) / 26.0))))
    try:
        font = ImageFont.load_default(size=font_size)
    except TypeError:
        font = ImageFont.load_default()

    shadow_color = (8, 12, 18, 155)
    text_color = (224, 232, 240, 185)

    def _measure(label: str) -> Tuple[int, int]:
        bbox = draw.textbbox((0, 0), label, font=font)
        return int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])

    def _draw_label(label: str, x: int, y: int) -> None:
        draw.text((x + 1, y + 1), label, font=font, fill=shadow_color)
        draw.text((x, y), label, font=font, fill=text_color)

    rw, rh = _measure("R")
    lw, lh = _measure("L")
    pad = max(4, int(margin))

    _draw_label("R", pad, max(pad, (h - rh) // 2))
    _draw_label("L", max(pad, w - pad - lw), max(pad, (h - lh) // 2))

    return Image.alpha_composite(base, overlay).convert("RGB")


@dataclass(frozen=True)
class SampledVolumeSlice:
    """Single equidistant axial slice encoded in MedGemma 1.5 multi-window RGB format."""

    slice_label: str
    slice_index_z: int
    z_position_mm: Optional[float]
    png_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _window_to_u8_scalar(hu_val: float, hu_min: float, hu_max: float) -> int:
    if hu_val <= hu_min:
        return 0
    if hu_val >= hu_max:
        return 255
    scaled = ((hu_val - hu_min) / (hu_max - hu_min)) * 255.0
    return int(max(0, min(255, round(scaled))))


def encode_ct_slice_medgemma_rgb(hu_slice_2d: Any) -> Any:
    """
    Google's official MedGemma 1.5 3D CT multi-window RGB encoding:
      - Red channel   : Wide window        [-1024, 1024] HU -> [0, 255] (lung/air to bone)
      - Green channel : Soft-tissue window [-135,  215]  HU -> [0, 255] (organs, fat, masses)
      - Blue channel  : Narrow fluid/blood [0,     80]   HU -> [0, 255] (effusions, ascites, lesions)
    Supports both NumPy 2D arrays and pure-Python nested 2D lists.
    """
    try:
        import numpy as np

        arr = np.asarray(hu_slice_2d, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D HU slice, got shape {arr.shape}.")

        def _scale_ch(lo: float, hi: float) -> Any:
            norm = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
            return np.round(norm * 255.0).astype(np.uint8)

        r = _scale_ch(-1024.0, 1024.0)
        g = _scale_ch(-135.0, 215.0)
        b = _scale_ch(0.0, 80.0)
        return np.stack([r, g, b], axis=-1)
    except ImportError:
        return [
            [
                [
                    _window_to_u8_scalar(float(val), -1024.0, 1024.0),
                    _window_to_u8_scalar(float(val), -135.0, 215.0),
                    _window_to_u8_scalar(float(val), 0.0, 80.0),
                ]
                for val in row
            ]
            for row in hu_slice_2d
        ]


def compute_equidistant_z_indices(nz: int, max_slices: int = 24) -> List[int]:
    """Select `min(nz, max_slices)` equidistant Z indices ordered superior-to-inferior (RAS Z desc)."""
    if nz <= 0:
        raise ValueError(f"Volume Z dimension must be positive, got {nz}.")
    capped = max(1, min(int(max_slices), 85, nz))
    if capped == 1:
        return [nz // 2]
    # Evenly spaced superior -> inferior indices (highest Z to lowest Z in RAS)
    indices: List[int] = []
    for k in range(capped):
        z_idx = int(round((nz - 1) - (k * (nz - 1)) / float(capped - 1)))
        z_idx = max(0, min(nz - 1, z_idx))
        if not indices or z_idx != indices[-1]:
            indices.append(z_idx)
    return indices


def sample_equidistant_volume_slices(
    volume_hu: Any,
    output_dir: Optional[str | Path] = None,
    max_slices: int = 24,
    spacing_z_mm: Optional[float] = None,
    panel_size: int = 384,
    draw_rl_markers: bool = True,
) -> List[SampledVolumeSlice]:
    """
    Extract ordered equidistant axial CT slices across the entire 3D volume (superior -> inferior)
    in standard radiological orientation (patient's Right on viewer's Left), encode each slice via
    `encode_ct_slice_medgemma_rgb`, label `SLICE 1` .. `SLICE N`, and optionally persist PNGs
    inside `output_dir / 'medgemma_slices'`.
    """
    try:
        import numpy as np
        from PIL import Image
    except ImportError as exc:
        raise ImportError(
            "numpy and Pillow (`PIL`) are required to render multi-window RGB CT slices."
        ) from exc

    vol = np.asarray(volume_hu, dtype=np.float32)
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D HU volume, got shape {vol.shape}.")

    nz = int(vol.shape[2])
    z_indices = compute_equidistant_z_indices(nz=nz, max_slices=max_slices)
    out_folder: Optional[Path] = None
    if output_dir is not None:
        out_folder = Path(output_dir).expanduser().resolve() / "medgemma_slices"
        out_folder.mkdir(parents=True, exist_ok=True)

    sampled: List[SampledVolumeSlice] = []
    for i, z_idx in enumerate(z_indices, start=1):
        label = f"SLICE {i}"
        z_mm = round(float(z_idx) * float(spacing_z_mm), 2) if spacing_z_mm is not None else None
        png_str: Optional[str] = None
        if out_folder is not None:
            rgb_u8 = encode_ct_slice_medgemma_rgb(
                orient_slice_radiological(vol[:, :, z_idx], "axial")
            )
            pil_img = Image.fromarray(rgb_u8, mode="RGB").resize(
                (panel_size, panel_size), resample=Image.Resampling.BILINEAR
            )
            if draw_rl_markers:
                pil_img = overlay_rl_markers(pil_img)
            png_path = out_folder / f"slice_{i:02d}_z{z_idx:03d}.png"
            pil_img.save(png_path)
            png_str = str(png_path)
        sampled.append(
            SampledVolumeSlice(
                slice_label=label,
                slice_index_z=z_idx,
                z_position_mm=z_mm,
                png_path=png_str,
            )
        )
    return sampled


def render_pathology_finding_montage(
    volume_normalized: Any,
    organ_mask: Optional[Any],
    pathology_mask: Any,
    output_dir: str | Path,
    slug: str,
    centroid_voxel: Optional[Tuple[float, float, float]] = None,
    panel_size: int = 384,
) -> Tuple[str, str, Tuple[int, int, int]]:
    """
    Render dedicated `pathology_<slug>_axial.png` (clean unannotated slice in radiological
    orientation with subtle R/L markers) and `pathology_<slug>_key_slices.png` (3-plane
    contoured montage centered on the lesion).
    """
    import numpy as np
    from scipy import ndimage

    vol = np.asarray(volume_normalized, dtype=np.float32)
    nx, ny, nz = vol.shape
    path_arr = np.asarray(pathology_mask) > 0
    org_arr = (np.asarray(organ_mask) > 0) if organ_mask is not None else None
    if org_arr is not None and org_arr.shape != vol.shape:
        org_arr = None

    if centroid_voxel is not None:
        px, py, pz = centroid_voxel
    else:
        px, py, pz = ndimage.center_of_mass(path_arr)
    pix = int(min(max(round(px), 0), nx - 1))
    piy = int(min(max(round(py), 0), ny - 1))
    piz = int(min(max(round(pz), 0), nz - 1))

    out_path = Path(output_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    axial_file = out_path / f"pathology_{slug}_axial.png"
    montage_file = out_path / f"pathology_{slug}_key_slices.png"

    _render_rgb_panel(
        orient_slice_radiological(vol[:, :, piz], "axial"),
        None,
        None,
        False,
        panel_size,
        draw_rl_markers=True,
    ).save(axial_file)
    _build_3plane_montage(vol, org_arr, path_arr, pix, piy, piz, panel_size).save(montage_file)
    return str(axial_file), str(montage_file), (pix, piy, piz)


def render_multiphase_lesion_comparison(
    phase_volumes_normalized: Dict[str, Any],
    lesion_mask: Optional[Any],
    slice_z: int,
    output_path: str | Path,
    panel_size: int = 384,
) -> str:
    """
    Render side-by-side radiological axial panels (e.g., `Non-Contrast | Arterial | Portal Venous | Delayed`)
    with subtle `R`/`L` markers, phase title labels, and amber lesion contours when multiple
    CT contrast phases are available.
    """
    from PIL import Image, ImageDraw, ImageFont

    ordered_keys = [
        k for k in ("non_contrast", "arterial", "portal_venous", "delayed") if k in phase_volumes_normalized
    ]
    for k in phase_volumes_normalized:
        if k not in ordered_keys:
            ordered_keys.append(k)
    if not ordered_keys:
        raise ValueError("phase_volumes_normalized must contain at least one phase.")

    gap = 8
    header_h = 28
    canvas = Image.new(
        "RGB",
        (panel_size * len(ordered_keys) + gap * max(0, len(ordered_keys) - 1), panel_size + header_h),
        color=(15, 18, 24),
    )
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default(size=14)
    except TypeError:
        font = ImageFont.load_default()

    mask_2d = (
        orient_slice_radiological(lesion_mask[:, :, slice_z], "axial")
        if lesion_mask is not None
        else None
    )
    for idx, phase_key in enumerate(ordered_keys):
        vol = phase_volumes_normalized[phase_key]
        ct_2d = orient_slice_radiological(vol[:, :, slice_z], "axial")
        panel = _render_rgb_panel(
            ct_2d,
            None,
            mask_2d,
            draw_contours=mask_2d is not None,
            panel_size=panel_size,
            draw_rl_markers=True,
        )
        x_off = idx * (panel_size + gap)
        label = f"{phase_key.replace('_', ' ').title()} (Z={slice_z})"
        draw.text((x_off + 10, 6), label, fill=(226, 232, 240), font=font)
        canvas.paste(panel, (x_off, header_h))

    out_p = Path(output_path).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_p)
    return str(out_p)


@dataclass(frozen=True)
class MultiSliceArtifacts:
    """Paths and coordinates for multi-plane organ and peak-lesion slice PNGs."""

    slice_indices_xyz: Tuple[int, int, int]
    organ_z_levels: Tuple[int, int, int]
    axial_png: str
    coronal_png: str
    sagittal_png: str
    key_slices_png: str
    organ_superior_png: str
    organ_mid_png: str
    organ_inferior_png: str
    medgemma_input_slices: List[str]
    pathology_centroid_xyz: Optional[Tuple[int, int, int]] = None
    pathology_axial_png: Optional[str] = None
    pathology_key_slices_png: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _render_rgb_panel(
    slice_2d: Any,
    organ_mask_2d: Optional[Any],
    pathology_mask_2d: Optional[Any],
    draw_contours: bool,
    panel_size: int,
    draw_rl_markers: bool = False,
) -> Any:
    """Render one 2D `[0, 1]` CT plane to RGB Pillow image with optional crisp contours and R/L markers."""
    import numpy as np
    from PIL import Image
    from scipy import ndimage

    gray_u8 = np.clip(np.round(np.asarray(slice_2d, dtype=np.float32) * 255.0), 0, 255).astype(np.uint8)
    pil_gray = Image.fromarray(gray_u8, mode="L").resize(
        (panel_size, panel_size), resample=Image.Resampling.BILINEAR
    )
    rgb = np.stack([np.asarray(pil_gray)] * 3, axis=-1)

    if draw_contours and organ_mask_2d is not None and np.asarray(organ_mask_2d).any():
        m_pil = Image.fromarray(((np.asarray(organ_mask_2d) > 0).astype(np.uint8) * 255), mode="L").resize(
            (panel_size, panel_size), resample=Image.Resampling.NEAREST
        )
        m_bool = np.asarray(m_pil) > 0
        contour = m_bool ^ ndimage.binary_erosion(m_bool, iterations=2, border_value=0)
        rgb[contour, 0] = 255
        rgb[contour, 1] = 65
        rgb[contour, 2] = 65

    if draw_contours and pathology_mask_2d is not None and np.asarray(pathology_mask_2d).any():
        p_pil = Image.fromarray(((np.asarray(pathology_mask_2d) > 0).astype(np.uint8) * 255), mode="L").resize(
            (panel_size, panel_size), resample=Image.Resampling.NEAREST
        )
        p_bool = np.asarray(p_pil) > 0
        p_contour = p_bool ^ ndimage.binary_erosion(p_bool, iterations=2, border_value=0)
        rgb[p_contour, 0] = 250
        rgb[p_contour, 1] = 204
        rgb[p_contour, 2] = 21

    img = Image.fromarray(rgb, mode="RGB")
    if draw_rl_markers:
        img = overlay_rl_markers(img)
    return img


def _build_3plane_montage(
    vol_xyz: Any,
    organ_mask_xyz: Optional[Any],
    pathology_mask_xyz: Optional[Any],
    ix: int,
    iy: int,
    iz: int,
    panel_size: int,
) -> Any:
    """
    Create a side-by-side Axial | Coronal | Sagittal RGB montage centered at `(ix, iy, iz)`.
    Axial and Coronal views follow standard radiological orientation (patient's Right on
    viewer's Left) with subtle `R` / `L` orientation markers overlaid.
    """
    from PIL import Image

    planes = [
        (
            orient_slice_radiological(vol_xyz[:, :, iz], "axial"),
            orient_slice_radiological(organ_mask_xyz[:, :, iz], "axial") if organ_mask_xyz is not None else None,
            orient_slice_radiological(pathology_mask_xyz[:, :, iz], "axial") if pathology_mask_xyz is not None else None,
            True,
        ),
        (
            orient_slice_radiological(vol_xyz[:, iy, :], "coronal"),
            orient_slice_radiological(organ_mask_xyz[:, iy, :], "coronal") if organ_mask_xyz is not None else None,
            orient_slice_radiological(pathology_mask_xyz[:, iy, :], "coronal") if pathology_mask_xyz is not None else None,
            True,
        ),
        (
            orient_slice_radiological(vol_xyz[ix, :, :], "sagittal"),
            orient_slice_radiological(organ_mask_xyz[ix, :, :], "sagittal") if organ_mask_xyz is not None else None,
            orient_slice_radiological(pathology_mask_xyz[ix, :, :], "sagittal") if pathology_mask_xyz is not None else None,
            False,
        ),
    ]

    gap = 8
    montage = Image.new("RGB", (panel_size * 3 + gap * 2, panel_size), color=(15, 18, 24))
    for idx, (ct_2d, org_2d, path_2d, show_rl) in enumerate(planes):
        panel = _render_rgb_panel(
            ct_2d,
            org_2d,
            path_2d,
            draw_contours=True,
            panel_size=panel_size,
            draw_rl_markers=show_rl,
        )
        montage.paste(panel, (idx * (panel_size + gap), 0))
    return montage


def extract_informative_slices(
    volume_normalized: Any,
    output_dir: str | Path,
    focus_voxel_xyz: Optional[Tuple[float, float, float]] = None,
    organ_mask: Optional[Any] = None,
    pathology_mask: Optional[Any] = None,
    pathology_centroid_voxel: Optional[Tuple[float, float, float]] = None,
    panel_size: int = 384,
) -> MultiSliceArtifacts:
    """
    Extract 3–5 informative clean PNG slices (organ superior/mid/inferior + orthogonal planes +
    peak-lesion slice if detected) alongside contoured `key_slices.png` and optional
    `pathology_key_slices.png` inspection montages.
    """
    try:
        import numpy as np
        from scipy import ndimage
    except ImportError as exc:
        raise ImportError(
            "numpy, scipy, and Pillow (`PIL`) are required for multi-slice visual extraction."
        ) from exc

    vol = np.asarray(volume_normalized, dtype=np.float32)
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D volume for slice extraction, got shape {vol.shape}.")

    nx, ny, nz = vol.shape
    org_arr = (np.asarray(organ_mask) > 0) if organ_mask is not None else None
    if org_arr is not None and org_arr.shape != vol.shape:
        org_arr = None

    path_arr = (np.asarray(pathology_mask) > 0) if pathology_mask is not None else None
    if path_arr is not None and path_arr.shape != vol.shape:
        path_arr = None

    if focus_voxel_xyz is not None:
        ix = int(min(max(round(focus_voxel_xyz[0]), 0), nx - 1))
        iy = int(min(max(round(focus_voxel_xyz[1]), 0), ny - 1))
        iz = int(min(max(round(focus_voxel_xyz[2]), 0), nz - 1))
    else:
        ix, iy, iz = nx // 2, ny // 2, nz // 2

    # Compute informative inferior / mid / superior axial levels across the segmented organ Z span
    if org_arr is not None and org_arr.any():
        z_coords = np.argwhere(org_arr)[:, 2]
        z_min, z_max = int(z_coords.min()), int(z_coords.max())
        z_span = max(z_max - z_min, 1)
        z_inf = int(min(max(round(z_min + 0.25 * z_span), 0), nz - 1))
        z_mid = iz
        z_sup = int(min(max(round(z_min + 0.75 * z_span), 0), nz - 1))
    else:
        z_inf = int(round(0.30 * (nz - 1)))
        z_mid = iz
        z_sup = int(round(0.70 * (nz - 1)))

    out_path = Path(output_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    axial_path = out_path / "axial_slice.png"
    coronal_path = out_path / "coronal_slice.png"
    sagittal_path = out_path / "sagittal_slice.png"
    montage_path = out_path / "key_slices.png"
    sup_path = out_path / "organ_superior.png"
    mid_path = out_path / "organ_mid.png"
    inf_path = out_path / "organ_inferior.png"

    # Unannotated RGB slices in standard radiological orientation (R on viewer's left for Axial/Coronal)
    _render_rgb_panel(orient_slice_radiological(vol[:, :, iz], "axial"), None, None, False, panel_size, draw_rl_markers=True).save(axial_path)
    _render_rgb_panel(orient_slice_radiological(vol[:, iy, :], "coronal"), None, None, False, panel_size, draw_rl_markers=True).save(coronal_path)
    _render_rgb_panel(orient_slice_radiological(vol[ix, :, :], "sagittal"), None, None, False, panel_size, draw_rl_markers=False).save(sagittal_path)
    _render_rgb_panel(orient_slice_radiological(vol[:, :, z_sup], "axial"), None, None, False, panel_size, draw_rl_markers=True).save(sup_path)
    _render_rgb_panel(orient_slice_radiological(vol[:, :, z_mid], "axial"), None, None, False, panel_size, draw_rl_markers=True).save(mid_path)
    _render_rgb_panel(orient_slice_radiological(vol[:, :, z_inf], "axial"), None, None, False, panel_size, draw_rl_markers=True).save(inf_path)

    # Contoured 3-plane montage at organ focus
    _build_3plane_montage(vol, org_arr, path_arr, ix, iy, iz, panel_size).save(montage_path)

    # Start MedGemma's multi-slice input list: 3 orthogonal planes + distinct superior/inferior Z planes
    medgemma_inputs: List[str] = [str(axial_path), str(coronal_path), str(sagittal_path)]
    if z_sup != z_mid:
        medgemma_inputs.append(str(sup_path))
    if z_inf != z_mid and z_inf != z_sup and len(medgemma_inputs) < 5:
        medgemma_inputs.append(str(inf_path))

    # Optional dedicated peak-lesion slices when pathology mask is positive
    path_coords_xyz: Optional[Tuple[int, int, int]] = None
    path_axial_str: Optional[str] = None
    path_montage_str: Optional[str] = None

    if path_arr is not None and path_arr.any():
        if pathology_centroid_voxel is not None:
            px, py, pz = pathology_centroid_voxel
        else:
            px, py, pz = ndimage.center_of_mass(path_arr)
        pix = int(min(max(round(px), 0), nx - 1))
        piy = int(min(max(round(py), 0), ny - 1))
        piz = int(min(max(round(pz), 0), nz - 1))
        path_coords_xyz = (pix, piy, piz)

        path_axial_file = out_path / "pathology_axial.png"
        path_montage_file = out_path / "pathology_key_slices.png"
        _render_rgb_panel(
            orient_slice_radiological(vol[:, :, piz], "axial"),
            None,
            None,
            False,
            panel_size,
            draw_rl_markers=True,
        ).save(path_axial_file)
        _build_3plane_montage(vol, org_arr, path_arr, pix, piy, piz, panel_size).save(path_montage_file)

        path_axial_str = str(path_axial_file)
        path_montage_str = str(path_montage_file)

        # Guarantee the peak-lesion axial plane is included within the <=5 MedGemma slices
        if len(medgemma_inputs) >= 5:
            medgemma_inputs[-1] = path_axial_str
        else:
            medgemma_inputs.append(path_axial_str)

    return MultiSliceArtifacts(
        slice_indices_xyz=(ix, iy, iz),
        organ_z_levels=(z_inf, z_mid, z_sup),
        axial_png=str(axial_path),
        coronal_png=str(coronal_path),
        sagittal_png=str(sagittal_path),
        key_slices_png=str(montage_path),
        organ_superior_png=str(sup_path),
        organ_mid_png=str(mid_path),
        organ_inferior_png=str(inf_path),
        medgemma_input_slices=medgemma_inputs[:5],
        pathology_centroid_xyz=path_coords_xyz,
        pathology_axial_png=path_axial_str,
        pathology_key_slices_png=path_montage_str,
    )


# -----------------------------------------------------------------------------
# OmniRad SI v4.0 Sprint 3: Anatomy-Specific Regional 3-Window RGB Encoders,
# Candidate Prioritization & Native-Resolution Slab Pre-Extraction Engine
# -----------------------------------------------------------------------------

_V4_REGIONAL_WINDOWS: Dict[str, Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]] = {
    # Lung (W:1500, L:-600) | Mediastinal/Soft-Tissue (W:400, L:50) | Bone/Breast-wall (W:800, L:300)
    "thorax_breast_axilla": ((-1350.0, 150.0), (-150.0, 250.0), (-100.0, 700.0)),
    # Soft-Tissue (W:400, L:50) | Liver/Vascular [-45, 185] | Bone [-200, 1000]
    "abdomen": ((-150.0, 250.0), (-45.0, 185.0), (-200.0, 1000.0)),
    # Soft-Tissue (W:400, L:50) | Bone (W:1400, L:500) | Wide/Fat-Pelvis (W:400, L:-50)
    "pelvis_bones": ((-150.0, 250.0), (-200.0, 1200.0), (-250.0, 150.0)),
}

_REGION_ORGAN_KEYS: Dict[str, Tuple[str, ...]] = {
    "thorax_breast_axilla": ("lung_left", "lung_right", "breast_left", "breast_right", "heart", "aorta"),
    "abdomen": ("liver", "spleen", "pancreas", "kidney_left", "kidney_right", "gallbladder", "stomach"),
    "pelvis_bones": ("urinary_bladder", "prostate", "uterus"),
}


def _encode_three_window_rgb(
    hu_slice_2d: Any,
    r_win: Tuple[float, float],
    g_win: Tuple[float, float],
    b_win: Tuple[float, float],
) -> Any:
    """Encode a 2D HU slice into an RGB image using three explicit `(lo, hi)` HU windows."""
    r_lo, r_hi = float(r_win[0]), float(r_win[1])
    g_lo, g_hi = float(g_win[0]), float(g_win[1])
    b_lo, b_hi = float(b_win[0]), float(b_win[1])
    try:
        import numpy as np

        arr = np.asarray(hu_slice_2d, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D HU slice, got shape {arr.shape}.")

        def _scale_ch(lo: float, hi: float) -> Any:
            return np.round(np.clip((arr - lo) / max(hi - lo, 1e-6), 0.0, 1.0) * 255.0).astype(np.uint8)

        return np.stack([_scale_ch(r_lo, r_hi), _scale_ch(g_lo, g_hi), _scale_ch(b_lo, b_hi)], axis=-1)
    except ImportError:
        return [
            [
                [
                    _window_to_u8_scalar(float(val), r_lo, r_hi),
                    _window_to_u8_scalar(float(val), g_lo, g_hi),
                    _window_to_u8_scalar(float(val), b_lo, b_hi),
                ]
                for val in row
            ]
            for row in hu_slice_2d
        ]


def encode_thorax_breast_axilla_rgb(hu_slice_2d: Any) -> Any:
    """
    Thorax / Breast / Axilla 3-window RGB encoding:
      - Red   : Lung window               [-1350, 150] HU (W:1500, L:-600)
      - Green : Mediastinal / Soft-tissue [-150,  250] HU (W:400,  L:50)
      - Blue  : Bone / Breast-wall        [-100,  700] HU (W:800,  L:300)
    """
    r_w, g_w, b_w = _V4_REGIONAL_WINDOWS["thorax_breast_axilla"]
    return _encode_three_window_rgb(hu_slice_2d, r_w, g_w, b_w)


def encode_abdomen_regional_rgb(hu_slice_2d: Any) -> Any:
    """
    Abdomen regional 3-window RGB encoding:
      - Red   : Soft-tissue      [-150,  250] HU (W:400, L:50)
      - Green : Liver / Vascular [ -45,  185] HU
      - Blue  : Bone             [-200, 1000] HU
    """
    r_w, g_w, b_w = _V4_REGIONAL_WINDOWS["abdomen"]
    return _encode_three_window_rgb(hu_slice_2d, r_w, g_w, b_w)


def encode_pelvis_bones_rgb(hu_slice_2d: Any) -> Any:
    """
    Pelvis / Bones regional 3-window RGB encoding:
      - Red   : Soft-tissue      [-150,  250] HU (W:400,  L:50)
      - Green : Bone             [-200, 1200] HU (W:1400, L:500)
      - Blue  : Wide / Fat-pelvis [-250, 150] HU (W:400,  L:-50)
    """
    r_w, g_w, b_w = _V4_REGIONAL_WINDOWS["pelvis_bones"]
    return _encode_three_window_rgb(hu_slice_2d, r_w, g_w, b_w)


def get_regional_rgb_encoder(region: str) -> Any:
    """Dispatch the anatomy-specific 3-window RGB encoder callable for a v4.0 region."""
    reg = str(region or "abdomen").strip().lower()
    if reg == "thorax_breast_axilla":
        return encode_thorax_breast_axilla_rgb
    if reg == "abdomen":
        return encode_abdomen_regional_rgb
    if reg == "pelvis_bones":
        return encode_pelvis_bones_rgb
    if reg == "head_ich":
        from pipeline.vlm.medgemma2_vlm import encode_head_ct_slice_medgemma2_rgb

        return encode_head_ct_slice_medgemma2_rgb
    return encode_ct_slice_medgemma_rgb


def _rgb_to_pil_image(rgb_data: Any, panel_size: int = 384) -> Any:
    """Convert either a NumPy `(H, W, 3)` uint8 array or pure-Python nested list into a resized PIL Image."""
    from PIL import Image

    if hasattr(rgb_data, "shape") and hasattr(rgb_data, "dtype"):
        pil_img = Image.fromarray(rgb_data, mode="RGB")
    else:
        h = len(rgb_data)
        w = len(rgb_data[0]) if h > 0 else 0
        if h == 0 or w == 0:
            raise ValueError("Cannot convert empty RGB slice into a Pillow image.")
        buf = bytearray(h * w * 3)
        pos = 0
        for row in rgb_data:
            for px in row:
                buf[pos] = int(max(0, min(255, px[0])))
                buf[pos + 1] = int(max(0, min(255, px[1])))
                buf[pos + 2] = int(max(0, min(255, px[2])))
                pos += 3
        pil_img = Image.frombytes("RGB", (w, h), bytes(buf))

    if pil_img.size != (int(panel_size), int(panel_size)):
        pil_img = pil_img.resize((int(panel_size), int(panel_size)), resample=Image.Resampling.BILINEAR)
    return pil_img


def _candidate_priority_tier(candidate: Any) -> int:
    """
    Deterministic candidate priority tier so dedicated 3D detectors, Stage 3/4 pathology,
    and chest screen densities always outrank heuristic breast HU blobs on T4 candidate caps.
    """
    src = str(getattr(candidate, "source_detector", "") or "").lower()
    ftype = str(getattr(candidate, "finding_type", "") or "").lower()

    if "det_hu_breast" in src or ("breast" in ftype and "monai" not in src and "nnunet" not in src) or "fibroglandular" in ftype:
        return 4
    if "monai_lung_nodule" in src or "lymph_node" in src or "nodule_3d" in src or "nnunet" in src:
        return 0
    if (
        "stage3_4_pathology" in src
        or "hepatic_mass" in src
        or "hepatic_mass" in ftype
        or any(k in ftype for k in ("nodule", "consolidation", "pulmonary", "lung", "mediastin", "mass", "tumor"))
    ):
        return 1
    if "det_hu_chest_screen" in src or any(
        k in ftype or k in src for k in ("cyst", "calcif", "calculus", "bone", "ascites", "effusion", "opacity", "density")
    ):
        return 2
    if "coarse_global_ml_decoder" in src:
        return 3
    return 2


def prioritize_and_cap_region_candidates(
    candidates: Any,
    region: str,
    max_candidates: int = 8,
) -> Tuple[List[Any], List[Any]]:
    """
    Filter `candidates` to `region`, sort deterministically by detector priority tier and
    score/diameter/volume descending, and split into `(selected, deferred_overflow)`.
    """
    reg_norm = str(region or "").strip().lower()
    reg_cands = [c for c in (candidates or []) if str(getattr(c, "region", "")).strip().lower() == reg_norm]

    def _sort_key(c: Any) -> Tuple[int, float, float, float, str]:
        tier = _candidate_priority_tier(c)
        raw_sc = float(getattr(c, "raw_score", None) or 0.0)
        diam = float(getattr(c, "max_3d_diameter_mm", None) or 0.0)
        vol = float(getattr(c, "volume_cc", None) or 0.0)
        fid = str(getattr(c, "finding_id", "") or "")
        return (tier, -raw_sc, -diam, -vol, fid)

    ordered = sorted(reg_cands, key=_sort_key)
    cap = max(0, int(max_candidates))
    return ordered[:cap], ordered[cap:]


def _infer_volume_shape_3d(vol: Any) -> Tuple[int, int, int]:
    shape = getattr(vol, "shape", None)
    if shape is not None and len(shape) == 3:
        return (int(shape[0]), int(shape[1]), int(shape[2]))
    nx = len(vol)
    ny = len(vol[0]) if nx > 0 else 0
    nz = len(vol[0][0]) if ny > 0 else 0
    return (nx, ny, nz)


def _extract_axial_slice_2d(
    vol_3d: Any,
    z_idx: int,
    x_bounds: Optional[Tuple[int, int]] = None,
    y_bounds: Optional[Tuple[int, int]] = None,
) -> Any:
    """Extract an optionally XY-cropped axial 2D slice from a NumPy array or nested Python 3D list."""
    nx, ny, nz = _infer_volume_shape_3d(vol_3d)
    zi = max(0, min(nz - 1, int(z_idx)))
    x0, x1 = (max(0, min(nx - 1, int(x_bounds[0]))), max(0, min(nx - 1, int(x_bounds[1])))) if x_bounds else (0, nx - 1)
    y0, y1 = (max(0, min(ny - 1, int(y_bounds[0]))), max(0, min(ny - 1, int(y_bounds[1])))) if y_bounds else (0, ny - 1)
    if x1 < x0:
        x0, x1 = 0, nx - 1
    if y1 < y0:
        y0, y1 = 0, ny - 1

    if hasattr(vol_3d, "shape") and hasattr(vol_3d, "dtype"):
        return vol_3d[x0 : x1 + 1, y0 : y1 + 1, zi]
    return [[vol_3d[x][y][zi] for y in range(y0, y1 + 1)] for x in range(x0, x1 + 1)]


def _select_centered_slab_z_indices(center_z: int, z_min: int, z_max: int, slab_slices: int) -> List[int]:
    """Select up to `slab_slices` ordered distinct axial Z indices centered on `center_z` within `[z_min, z_max]`."""
    lo, hi = int(z_min), int(z_max)
    if hi < lo:
        lo, hi = hi, lo
    avail = hi - lo + 1
    n = max(1, min(int(slab_slices), avail))
    half = n // 2
    start = max(lo, min(hi - n + 1, int(center_z) - half))
    return [start + k for k in range(n)]


def extract_candidate_rgb_slab(
    candidate: Any,
    native_ref: Optional[Any] = None,
    coarse_volume_hu: Optional[Any] = None,
    slab_slices: int = 5,
    context_pad_mm: float = 20.0,
    panel_size: int = 384,
) -> Dict[str, Any]:
    """
    Pre-extract a candidate-centered multi-window RGB PIL slab BEFORE freeing 3D data and loading MedGemma 2.
    Prefers the disk-backed native-resolution memmap (`extract_native_roi_crop`); falls back cleanly
    to `coarse_volume_hu` when native cache is disabled or unavailable.
    """
    finding_id = str(getattr(candidate, "finding_id", "unknown"))
    region = str(getattr(candidate, "region", "abdomen"))
    rgb_encoder = get_regional_rgb_encoder(region)

    # Path A: Native-resolution memmap crop (preferred)
    native_bbox = getattr(candidate, "bbox_xyz_native", None)
    if native_ref is not None and native_bbox is not None and Path(native_ref.memmap_path).is_file():
        from pipeline.ingest_preprocess import extract_native_roi_crop

        crop_bundle = extract_native_roi_crop(native_ref, native_bbox, pad_mm=context_pad_mm)
        crop_hu = crop_bundle["crop_hu"]
        try:
            native_nz = int(native_ref.shape_xyz[2])
            cx0, cx1, cy0, cy1, cz0, cz1 = crop_bundle["crop_bbox_xyz"]
            center_z = getattr(candidate, "peak_z_native", None)
            if center_z is None:
                center_z = (int(native_bbox[4]) + int(native_bbox[5])) // 2
            center_z = max(0, min(native_nz - 1, int(center_z)))
            cz0_c = max(0, min(native_nz - 1, int(cz0)))
            cz1_c = max(cz0_c, min(native_nz - 1, int(cz1)))
            z_globals = _select_centered_slab_z_indices(int(center_z), cz0_c, cz1_c, slab_slices=slab_slices)
            assert all(0 <= gz < native_nz for gz in z_globals), f"Native Z out of bounds: {z_globals} vs {native_nz}"
            total_n = len(z_globals)
            pairs: List[Tuple[Any, str]] = []
            for k, gz in enumerate(z_globals, start=1):
                local_z = gz - cz0
                sl_2d = _extract_axial_slice_2d(crop_hu, local_z)
                rgb_2d = rgb_encoder(orient_slice_radiological(sl_2d, "axial"))
                pil_img = _rgb_to_pil_image(rgb_2d, panel_size=panel_size)
                pairs.append((pil_img, f"CANDIDATE {finding_id} SLAB {k}/{total_n} (NATIVE_Z={gz})"))
            if coarse_volume_hu is not None:
                _, _, coarse_nz = _infer_volume_shape_3d(coarse_volume_hu)
                if coarse_nz > 0:
                    raw_cz = getattr(candidate, "peak_z_coarse", None)
                    if raw_cz is None:
                        raw_cz = int(round(center_z * (coarse_nz - 1) / max(1, native_nz - 1)))
                    center_z_c = max(0, min(coarse_nz - 1, int(raw_cz)))
                    coarse_z_indices = _select_centered_slab_z_indices(
                        center_z_c, 0, coarse_nz - 1, slab_slices=len(z_globals)
                    )
                    assert all(0 <= cz < coarse_nz for cz in coarse_z_indices), (
                        f"Coarse Z out of bounds: {coarse_z_indices} vs {coarse_nz}"
                    )
                    return {
                        "finding_id": finding_id,
                        "region": region,
                        "source_space": "native_memmap",
                        "slice_indices": coarse_z_indices,
                        "native_slice_indices": z_globals,
                        "rgb_pil_pairs": pairs,
                    }
            return {
                "finding_id": finding_id,
                "region": region,
                "source_space": "native_memmap",
                "slice_indices": z_globals,
                "rgb_pil_pairs": pairs,
            }
        finally:
            del crop_hu

    # Path B: Coarse volume fallback when native memmap is disabled/missing
    if coarse_volume_hu is not None:
        import math

        nx, ny, nz = _infer_volume_shape_3d(coarse_volume_hu)
        if nz <= 0:
            return {
                "finding_id": finding_id,
                "region": region,
                "source_space": "unavailable",
                "slice_indices": [],
                "rgb_pil_pairs": [],
            }
        pad_vox = max(1, int(math.ceil(max(0.0, float(context_pad_mm)) / 2.0)))
        cbbox = getattr(candidate, "bbox_xyz_coarse", None)
        if cbbox is not None and len(cbbox) == 6:
            x_b = (max(0, int(cbbox[0]) - pad_vox), min(nx - 1, int(cbbox[1]) + pad_vox))
            y_b = (max(0, int(cbbox[2]) - pad_vox), min(ny - 1, int(cbbox[3]) + pad_vox))
            center_z = getattr(candidate, "peak_z_coarse", None)
            if center_z is None:
                center_z = (int(cbbox[4]) + int(cbbox[5])) // 2
        else:
            x_b, y_b = None, None
            center_z = getattr(candidate, "peak_z_coarse", None)
            if center_z is None:
                center_z = nz // 2

        center_z = max(0, min(nz - 1, int(center_z)))
        z_globals = _select_centered_slab_z_indices(center_z, 0, nz - 1, slab_slices=slab_slices)
        assert all(0 <= gz < nz for gz in z_globals), f"Coarse Z out of bounds: {z_globals} vs {nz}"
        total_n = len(z_globals)
        pairs = []
        for k, gz in enumerate(z_globals, start=1):
            sl_2d = _extract_axial_slice_2d(coarse_volume_hu, gz, x_bounds=x_b, y_bounds=y_b)
            rgb_2d = rgb_encoder(orient_slice_radiological(sl_2d, "axial"))
            pil_img = _rgb_to_pil_image(rgb_2d, panel_size=panel_size)
            pairs.append((pil_img, f"CANDIDATE {finding_id} SLAB {k}/{total_n} (COARSE_Z={gz})"))
        return {
            "finding_id": finding_id,
            "region": region,
            "source_space": "coarse_fallback",
            "slice_indices": z_globals,
            "rgb_pil_pairs": pairs,
        }

    return {
        "finding_id": finding_id,
        "region": region,
        "source_space": "unavailable",
        "slice_indices": [],
        "rgb_pil_pairs": [],
    }


def resolve_region_z_bounds(
    region: str,
    nz_coarse: int,
    organ_panel: Optional[Dict[str, Any]] = None,
) -> Tuple[int, int]:
    """Compute axial Z bounds `[z0, z1]` covering `region` from Stage 1 organ bboxes or anatomical thirds."""
    if nz_coarse <= 1:
        return (0, 0)
    reg = str(region or "abdomen").strip().lower()
    orgs = (organ_panel or {}).get("organs") or {}
    keys = _REGION_ORGAN_KEYS.get(reg, ())
    z_mins: List[int] = []
    z_maxs: List[int] = []
    for k in keys:
        bb = (orgs.get(k) or {}).get("bbox")
        if isinstance(bb, (list, tuple)) and len(bb) >= 6:
            z_mins.append(max(0, min(nz_coarse - 1, int(bb[4]))))
            z_maxs.append(max(0, min(nz_coarse - 1, int(bb[5]))))

    if z_mins and z_maxs:
        lo, hi = min(z_mins), max(z_maxs)
        if reg == "pelvis_bones":
            lo = 0
        return (lo, max(lo, hi))

    top = nz_coarse - 1
    if reg == "thorax_breast_axilla":
        return (int(round(0.62 * top)), top)
    if reg == "pelvis_bones":
        return (0, max(1, int(round(0.35 * top))))
    return (int(round(0.28 * top)), max(int(round(0.28 * top)), int(round(0.72 * top))))


def extract_regional_context_rgb_slices(
    region: str,
    coarse_volume_hu: Optional[Any],
    organ_panel: Optional[Dict[str, Any]] = None,
    max_context_slices: int = 8,
    panel_size: int = 384,
) -> Dict[str, Any]:
    """Extract equidistant anatomy-specific RGB context slices for a region fallback review."""
    reg = str(region or "abdomen").strip().lower()
    if coarse_volume_hu is None or max_context_slices <= 0:
        return {"region": reg, "z_bounds": (0, 0), "slice_indices": [], "rgb_pil_pairs": []}

    _, _, nz = _infer_volume_shape_3d(coarse_volume_hu)
    if nz <= 0:
        return {"region": reg, "z_bounds": (0, 0), "slice_indices": [], "rgb_pil_pairs": []}

    z0, z1 = resolve_region_z_bounds(reg, nz, organ_panel=organ_panel)
    span = z1 - z0 + 1
    n_take = max(1, min(int(max_context_slices), span))
    if n_take == 1:
        z_list = [(z0 + z1) // 2]
    else:
        raw_zs = [int(round(z0 + i * (z1 - z0) / float(n_take - 1))) for i in range(n_take)]
        z_list = sorted(dict.fromkeys(max(0, min(nz - 1, z)) for z in raw_zs))

    rgb_encoder = get_regional_rgb_encoder(reg)
    pairs: List[Tuple[Any, str]] = []
    for i, gz in enumerate(z_list, start=1):
        sl_2d = _extract_axial_slice_2d(coarse_volume_hu, gz)
        rgb_2d = rgb_encoder(orient_slice_radiological(sl_2d, "axial"))
        pil_img = _rgb_to_pil_image(rgb_2d, panel_size=panel_size)
        pairs.append((pil_img, f"REGION {reg} SLICE {i} (Z={gz})"))

    return {
        "region": reg,
        "z_bounds": (z0, z1),
        "slice_indices": z_list,
        "rgb_pil_pairs": pairs,
    }


def preextract_all_v4_regional_packages(
    candidates: Any,
    regions: Any,
    native_ref: Optional[Any],
    coarse_volume_hu: Optional[Any],
    organ_panel: Optional[Dict[str, Any]],
    ceiling_spec: Dict[str, Any],
    max_candidates_override: Optional[int] = None,
    panel_size: int = 384,
) -> Dict[str, Dict[str, Any]]:
    """
    Build compact in-memory 2D PIL RGB packages across all requested anatomical regions
    BEFORE freeing 3D HU arrays / memmaps and BEFORE loading MedGemma 2 into VRAM.
    """
    max_cands = (
        int(max_candidates_override)
        if max_candidates_override is not None
        else int(ceiling_spec.get("max_candidates_per_region", 8))
    )
    slab_n = max(1, int(ceiling_spec.get("slab_slices_per_candidate", 5)))
    ctx_n = max(1, int(ceiling_spec.get("regional_context_slices", 8)))
    max_pass_slices = max(1, int(ceiling_spec.get("max_slices_per_pass", 32)))

    packages: Dict[str, Dict[str, Any]] = {}
    for region in regions:
        reg_norm = str(region or "").strip().lower()
        if not reg_norm:
            continue
        selected, deferred = prioritize_and_cap_region_candidates(
            candidates=candidates,
            region=reg_norm,
            max_candidates=max_cands,
        )
        candidate_slabs: Dict[str, Dict[str, Any]] = {}
        used_cand_slices = 0
        for cand in selected:
            fid = str(getattr(cand, "finding_id"))
            slab_pkg = extract_candidate_rgb_slab(
                candidate=cand,
                native_ref=native_ref,
                coarse_volume_hu=coarse_volume_hu,
                slab_slices=slab_n,
                panel_size=panel_size,
            )
            candidate_slabs[fid] = slab_pkg
            used_cand_slices += len(slab_pkg.get("rgb_pil_pairs") or [])

        context_budget = min(ctx_n, max_pass_slices)
        regional_context = extract_regional_context_rgb_slices(
            region=reg_norm,
            coarse_volume_hu=coarse_volume_hu,
            organ_panel=organ_panel,
            max_context_slices=context_budget,
            panel_size=panel_size,
        )
        packages[reg_norm] = {
            "region": reg_norm,
            "selected_candidates": selected,
            "deferred_candidates": deferred,
            "candidate_slabs": candidate_slabs,
            "regional_context": regional_context,
            "total_candidate_slab_slices": used_cand_slices,
            "max_slices_per_pass": max_pass_slices,
        }
    return packages
