"""
Deterministic 3D Mask Measurement & Curated Pathology Prompt Catalog (`pipeline/segment_measure.py`, v3.1).

Computes exact physical volume, 3D/axial Feret diameters, centroid, bounding box,
foreground probability %, and NIfTI mask persistence from any 3D segmentation mask
(nnU-Net v2, TotalSegmentator, MONAI WholeBody CT, or deterministic HU detectors).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pipeline.ingest_preprocess import validate_spacing_mm


@dataclass(frozen=True)
class BoundingBoxVoxel:
    """Inclusive 3D bounding box in voxel index coordinates `(x, y, z)`."""

    x_min: int
    x_max: int
    y_min: int
    y_max: int
    z_min: int
    z_max: int


@dataclass(frozen=True)
class SegmentationMeasurement:
    """Deterministic quantitative measurements derived from a 3D binary mask + model probabilities."""

    prompt: str
    detected: bool
    voxel_count: int
    spacing_mm: Tuple[float, float, float]
    volume_mm3: float
    volume_cc: float
    max_diameter_mm: float
    max_axial_diameter_mm: float
    centroid_voxel: Optional[Tuple[float, float, float]]
    centroid_mm: Optional[Tuple[float, float, float]]
    bounding_box_voxel: Optional[BoundingBoxVoxel]
    mean_probability_pct: Optional[float] = None
    model_name: str = "nnU-Net v2"
    mask_nifti_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize measurement results to a JSON-safe dictionary."""
        return asdict(self)


def _exact_max_pairwise_distance(points_mm: Any) -> float:
    """Compute exact maximum Euclidean distance (mm) among 2D or 3D points."""
    import numpy as np
    from scipy.spatial import ConvexHull, QhullError
    from scipy.spatial.distance import pdist

    pts = np.asarray(points_mm, dtype=np.float64)
    n_points = pts.shape[0]
    if n_points < 2:
        return 0.0

    candidate_pts = pts
    if n_points > pts.shape[1] + 1:
        try:
            hull = ConvexHull(pts)
            candidate_pts = pts[hull.vertices]
        except QhullError:
            candidate_pts = np.unique(pts, axis=0)

    if candidate_pts.shape[0] < 2:
        return 0.0

    return float(pdist(candidate_pts, metric="euclidean").max())


def compute_foreground_probability_pct(
    probability_volume: Any,
    binary_mask: Any,
) -> float:
    """Compute a real `[0.0, 100.0]` foreground probability percentage from a 3D probability map."""
    import numpy as np

    probs = np.asarray(probability_volume, dtype=np.float64)
    mask_bool = np.asarray(binary_mask) > 0
    if probs.shape != mask_bool.shape:
        raise ValueError(
            f"Probability volume shape {probs.shape} does not match binary mask shape {mask_bool.shape}."
        )
    if probs.size == 0:
        return 0.0

    if float(probs.min()) < -1e-4 or float(probs.max()) > 1.0 + 1e-4:
        probs = 1.0 / (1.0 + np.exp(-np.clip(probs, -60.0, 60.0)))
    else:
        probs = np.clip(probs, 0.0, 1.0)

    if mask_bool.any():
        prob_pct = float(probs[mask_bool].mean() * 100.0)
    else:
        prob_pct = float(probs.max() * 100.0)

    return round(min(max(prob_pct, 0.0), 100.0), 2)


def compute_mask_measurements(
    binary_mask: Any,
    spacing_mm: Tuple[float, float, float],
    prompt: str,
    mask_nifti_path: Optional[str] = None,
    probability_volume: Optional[Any] = None,
    mean_probability_pct: Optional[float] = None,
    model_name: str = "nnU-Net v2",
) -> SegmentationMeasurement:
    """
    Deterministically compute physical volume, diameter, centroid, bounding box, and
    optional real foreground probability (%) from a 3D binary mask and spacing `(dx, dy, dz)`.
    """
    try:
        import numpy as np
        from scipy import ndimage
    except ImportError as exc:
        raise ImportError(
            "numpy and scipy are required for deterministic mask measurement."
        ) from exc

    dx, dy, dz = validate_spacing_mm(spacing_mm, label="measurement")
    mask = np.asarray(binary_mask)
    if mask.ndim != 3:
        raise ValueError(f"Expected a 3D binary mask, got shape {mask.shape}.")

    mask_bool = mask > 0
    voxel_count = int(mask_bool.sum())

    computed_prob_pct: Optional[float] = mean_probability_pct
    if computed_prob_pct is None and probability_volume is not None:
        computed_prob_pct = compute_foreground_probability_pct(probability_volume, mask_bool)

    if voxel_count == 0:
        return SegmentationMeasurement(
            prompt=prompt,
            detected=False,
            voxel_count=0,
            spacing_mm=(dx, dy, dz),
            volume_mm3=0.0,
            volume_cc=0.0,
            max_diameter_mm=0.0,
            max_axial_diameter_mm=0.0,
            centroid_voxel=None,
            centroid_mm=None,
            bounding_box_voxel=None,
            mean_probability_pct=computed_prob_pct,
            model_name=model_name,
            mask_nifti_path=mask_nifti_path,
        )

    voxel_volume_mm3 = dx * dy * dz
    volume_mm3 = float(voxel_count * voxel_volume_mm3)
    volume_cc = float(volume_mm3 / 1000.0)

    cx, cy, cz = ndimage.center_of_mass(mask_bool)
    centroid_voxel = (float(cx), float(cy), float(cz))
    centroid_mm = (float(cx * dx), float(cy * dy), float(cz * dz))

    nonzero_coords = np.argwhere(mask_bool)
    mins = nonzero_coords.min(axis=0)
    maxs = nonzero_coords.max(axis=0)
    bbox = BoundingBoxVoxel(
        x_min=int(mins[0]),
        x_max=int(maxs[0]),
        y_min=int(mins[1]),
        y_max=int(maxs[1]),
        z_min=int(mins[2]),
        z_max=int(maxs[2]),
    )

    eroded_3d = ndimage.binary_erosion(mask_bool, border_value=0)
    surface_3d = mask_bool ^ eroded_3d
    surface_coords = np.argwhere(surface_3d)
    if surface_coords.shape[0] == 0:
        surface_coords = nonzero_coords
    spacing_vec = np.array([dx, dy, dz], dtype=np.float64)
    max_diameter_mm = _exact_max_pairwise_distance(surface_coords.astype(np.float64) * spacing_vec)

    max_axial_diameter_mm = 0.0
    xy_spacing = np.array([dx, dy], dtype=np.float64)
    for z_idx in range(bbox.z_min, bbox.z_max + 1):
        slice_2d = mask_bool[:, :, z_idx]
        if not slice_2d.any():
            continue
        eroded_2d = ndimage.binary_erosion(slice_2d, border_value=0)
        boundary_2d = slice_2d ^ eroded_2d
        pts_2d = np.argwhere(boundary_2d)
        if pts_2d.shape[0] < 2:
            pts_2d = np.argwhere(slice_2d)
        slice_diam_mm = _exact_max_pairwise_distance(pts_2d.astype(np.float64) * xy_spacing)
        if slice_diam_mm > max_axial_diameter_mm:
            max_axial_diameter_mm = slice_diam_mm

    return SegmentationMeasurement(
        prompt=prompt,
        detected=True,
        voxel_count=voxel_count,
        spacing_mm=(dx, dy, dz),
        volume_mm3=round(volume_mm3, 4),
        volume_cc=round(volume_cc, 4),
        max_diameter_mm=round(max_diameter_mm, 4),
        max_axial_diameter_mm=round(max_axial_diameter_mm, 4),
        centroid_voxel=(
            round(centroid_voxel[0], 3),
            round(centroid_voxel[1], 3),
            round(centroid_voxel[2], 3),
        ),
        centroid_mm=(
            round(centroid_mm[0], 3),
            round(centroid_mm[1], 3),
            round(centroid_mm[2], 3),
        ),
        bounding_box_voxel=bbox,
        mean_probability_pct=computed_prob_pct,
        model_name=model_name,
        mask_nifti_path=mask_nifti_path,
    )


def save_mask_nifti(binary_mask: Any, affine: Any, output_path: str | Path) -> Path:
    """Save a 3D binary segmentation mask as a compressed `.nii.gz` file."""
    try:
        import nibabel as nib
        import numpy as np
    except ImportError as exc:
        raise ImportError("nibabel and numpy are required to save NIfTI masks.") from exc

    dest = Path(output_path).expanduser().resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    mask_u8 = (np.asarray(binary_mask) > 0).astype(np.uint8)
    nifti_img = nib.Nifti1Image(mask_u8, np.asarray(affine, dtype=np.float64))
    nib.save(nifti_img, str(dest))
    return dest


REGION_PATHOLOGY_PANELS: Dict[str, Tuple[str, ...]] = {
    "abdomen": (
        "liver tumor",
        "liver cyst",
        "kidney tumor",
        "kidney cyst",
        "pancreatic tumor",
        "pancreatic cyst",
        "gallstone",
        "ascites",
    ),
    "chest": (
        "lung nodule",
        "lung tumor",
        "lung consolidation",
        "pleural effusion",
        "lymph node enlargement",
    ),
    "chest_abdomen": (
        "liver tumor",
        "liver cyst",
        "kidney tumor",
        "kidney cyst",
        "pancreatic tumor",
        "pancreatic cyst",
        "gallstone",
        "ascites",
        "lung nodule",
        "lung tumor",
        "lung consolidation",
        "pleural effusion",
        "lymph node enlargement",
    ),
    "head": (
        "brain hemorrhage",
        "brain tumor",
        "brain edema",
        "hydrocephalus",
    ),
    "whole_body": (
        "liver tumor",
        "liver cyst",
        "kidney tumor",
        "kidney cyst",
        "pancreatic tumor",
        "pancreatic cyst",
        "gallstone",
        "ascites",
        "lung nodule",
        "lung tumor",
        "lung consolidation",
        "pleural effusion",
        "lymph node enlargement",
    ),
    "thorax_breast_axilla": (
        "lung nodule",
        "lung tumor",
        "lung consolidation",
        "pleural effusion",
        "breast mass",
        "axillary lymphadenopathy",
        "mediastinal lymphadenopathy",
    ),
    "pelvis_bones": (
        "pelvic lymphadenopathy",
        "bone sclerotic lesion",
        "bone lytic lesion",
        "free pelvic fluid",
    ),
    "cap": (
        "lung nodule",
        "lung consolidation",
        "pleural effusion",
        "breast mass",
        "axillary lymphadenopathy",
        "liver tumor",
        "liver cyst",
        "kidney cyst",
        "pancreatic cyst",
        "ascites",
        "bone sclerotic lesion",
    ),
}


def compute_organ_coarse_bbox(
    organ_label_map: Any,
    organ_ids: Tuple[int, ...],
) -> Optional[Tuple[int, int, int, int, int, int]]:
    """
    Compute inclusive `(x0, x1, y0, y1, z0, z1)` coarse-atlas voxel bounding box covering
    all voxels whose integer ID belongs to `organ_ids`. Works with NumPy and pure-Python lists.
    """
    if organ_label_map is None or not organ_ids:
        return None
    id_set = {int(i) for i in organ_ids}
    try:
        import numpy as np

        arr = np.asarray(organ_label_map, dtype=np.int32)
        mask = np.isin(arr, list(id_set))
        if not mask.any():
            return None
        coords = np.argwhere(mask)
        mins = coords.min(axis=0)
        maxs = coords.max(axis=0)
        return (int(mins[0]), int(maxs[0]), int(mins[1]), int(maxs[1]), int(mins[2]), int(maxs[2]))
    except ImportError:
        x0 = y0 = z0 = None
        x1 = y1 = z1 = None
        for x, plane in enumerate(organ_label_map):
            for y, row in enumerate(plane):
                for z, val in enumerate(row):
                    if int(val) in id_set:
                        if x0 is None:
                            x0 = x1 = x
                            y0 = y1 = y
                            z0 = z1 = z
                        else:
                            if x < x0:
                                x0 = x
                            elif x > x1:
                                x1 = x
                            if y < y0:
                                y0 = y
                            elif y > y1:
                                y1 = y
                            if z < z0:
                                z0 = z
                            elif z > z1:
                                z1 = z
        if x0 is None:
            return None
        return (x0, x1, y0, y1, z0, z1)


def slugify_prompt(prompt: str) -> str:
    """Convert a pathology prompt such as 'liver tumor' into a filename-safe slug."""
    cleaned = "".join(ch if ch.isalnum() else "_" for ch in prompt.strip().lower())
    return "_".join(part for part in cleaned.split("_") if part) or "finding"


def get_region_pathology_prompts(
    region: str = "abdomen",
    explicit_pathology_prompt: Optional[str] = None,
    auto_sweep: bool = True,
) -> List[str]:
    """
    Build a deduplicated list of curated pathology screening targets combining optional
    explicit prompt(s) and anatomical region panels.
    """
    prompts: List[str] = []
    seen = set()

    def _add(item: str) -> None:
        norm = " ".join(item.strip().lower().split())
        if norm and norm not in seen:
            seen.add(norm)
            prompts.append(norm)

    if explicit_pathology_prompt and explicit_pathology_prompt.strip():
        for part in explicit_pathology_prompt.split(","):
            if part.strip():
                _add(part)

    if auto_sweep or not prompts:
        region_key = region.strip().lower()
        if region_key not in REGION_PATHOLOGY_PANELS:
            valid = ", ".join(sorted(REGION_PATHOLOGY_PANELS.keys()))
            raise ValueError(f"Unsupported CT region '{region}'. Valid regions: {valid}")
        if auto_sweep:
            for item in REGION_PATHOLOGY_PANELS[region_key]:
                _add(item)

    return prompts
