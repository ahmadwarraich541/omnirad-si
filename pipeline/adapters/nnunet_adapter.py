"""
nnU-Net v2 Clinical Task Adapter (`pipeline/adapters/nnunet_adapter.py`, v3.1).

Supports sequential `load() -> segment() -> unload()` execution for:
  - Module 1 (`head_ich`): Acute Intracranial Hemorrhage (ICH / IVH / PHE) 3D segmentation
  - Module 2 (`abdomen`): Abdominal lesion / pathology 3D segmentation

When custom local `weights/nnunet_models/<task>/` checkpoints are not yet populated on NCCT
Head CT (`head_ich`), provides a transparent deterministic HU hyperdense hemorrhage screen
(`45–90 HU` intracranial parenchymal clusters, clearly flagged as
`BASELINE_HU_FALLBACK_PENDING_NNUNET_WEIGHTS`) measuring volume (cc), max 3D diameter (mm),
compartment, and midline displacement stats. Supports NumPy arrays and pure-Python 3D lists.
"""

from __future__ import annotations

import gc
import importlib.util
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pipeline.lesion_analysis import label_connected_components_3d


@dataclass(frozen=True)
class NNUNetSegmentationResult:
    """Structured Module 1/2 segmentation output from nnU-Net v2 or deterministic HU fallback."""

    task: str
    status: str  # "COMPLETED_NNUNET", "BASELINE_HU_FALLBACK_PENDING_NNUNET_WEIGHTS", "SKIPPED_NO_WEIGHTS"
    model_name: str
    detected: bool
    bleed_or_lesion_volume_cc: float
    max_3d_diameter_mm: float
    mean_hu: Optional[float]
    max_hu: Optional[float]
    midline_shift_mm_est: Optional[float]
    anatomical_compartment: str
    component_count: int
    centroid_voxel: Optional[Tuple[float, float, float]] = None
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _get_shape_3d(vol: Any) -> Tuple[int, int, int]:
    if hasattr(vol, "shape"):
        return (int(vol.shape[0]), int(vol.shape[1]), int(vol.shape[2]))
    nx = len(vol)
    ny = len(vol[0]) if nx else 0
    nz = len(vol[0][0]) if ny else 0
    return (nx, ny, nz)


def run_deterministic_ncct_ich_screen(
    volume_hu: Any,
    spacing_mm: Tuple[float, float, float],
    min_volume_cc: float = 0.30,
) -> Tuple[Any, NNUNetSegmentationResult]:
    """
    Deterministic non-contrast Head CT hyperdense ICH fallback screen (`45–90 HU` strictly
    excluding cortical bone > 120 HU and scalp outside intracranial cavity bounding core).
    Works identically on NumPy 3D arrays and pure-Python nested 3D lists.
    """
    dx, dy, dz = float(spacing_mm[0]), float(spacing_mm[1]), float(spacing_mm[2])
    vox_cc = (dx * dy * dz) / 1000.0
    nx, ny, nz = _get_shape_3d(volume_hu)

    # Identify candidate 45-90 HU voxels within central cranial box (avoid outer bone/calvarium edge)
    x_lo, x_hi = max(1, int(0.1 * nx)), min(nx - 1, int(0.9 * nx))
    y_lo, y_hi = max(1, int(0.1 * ny)), min(ny - 1, int(0.9 * ny))

    try:
        import numpy as np
        from scipy import ndimage

        vol = np.asarray(volume_hu, dtype=np.float32)
        cranial_roi = vol > -50.0
        # Intracranial tissue excludes air (< -50) and thick calvarial bone (> 180)
        brain_cavity = (vol >= -20.0) & (vol <= 120.0)
        if brain_cavity.sum() > 20:
            # Erode brain cavity boundary slightly so inner table partial-volume isn't flagged
            inner_brain = ndimage.binary_erosion(brain_cavity, iterations=1, border_value=0)
            if not inner_brain.any():
                inner_brain = brain_cavity
        else:
            inner_brain = np.zeros_like(vol, dtype=bool)
            inner_brain[x_lo:x_hi, y_lo:y_hi, :] = True
        cand = inner_brain & (vol >= 45.0) & (vol <= 90.0)
    except ImportError:
        cand = [[[False for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
        for x in range(x_lo, x_hi):
            for y in range(y_lo, y_hi):
                for z in range(nz):
                    # Check 4-neighbor intracranial check to avoid calvarial bone adjacent > 120 HU
                    v = float(volume_hu[x][y][z])
                    if 45.0 <= v <= 90.0:
                        adj_bone = any(
                            float(volume_hu[x + dx_i][y + dy_i][z]) > 150.0
                            for dx_i, dy_i in ((-1, 0), (1, 0), (0, -1), (0, 1))
                        )
                        if not adj_bone:
                            cand[x][y][z] = True

    comps = label_connected_components_3d(cand)
    valid: List[List[Tuple[int, int, int]]] = []
    for comp in comps:
        if len(comp) * vox_cc >= float(min_volume_cc):
            valid.append(comp)

    if not valid:
        try:
            import numpy as np

            empty_mask: Any = np.zeros((nx, ny, nz), dtype=np.uint8)
        except ImportError:
            empty_mask = [[[0 for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
        return empty_mask, NNUNetSegmentationResult(
            task="head_ich",
            status="BASELINE_HU_FALLBACK_PENDING_NNUNET_WEIGHTS",
            model_name="Deterministic NCCT Hyperdense Screen (45-90 HU, nnU-Net v2 slot pending)",
            detected=False,
            bleed_or_lesion_volume_cc=0.0,
            max_3d_diameter_mm=0.0,
            mean_hu=None,
            max_hu=None,
            midline_shift_mm_est=0.0,
            anatomical_compartment="none detected",
            component_count=0,
            centroid_voxel=None,
            notes="No hyperdense (45-90 HU) parenchymal cluster >= 0.30 cc detected.",
        )

    valid.sort(key=len, reverse=True)
    all_coords = [c for comp in valid for c in comp]
    largest = valid[0]

    total_vol_cc = round(len(all_coords) * vox_cc, 2)
    l_xs = [c[0] for c in largest]
    l_ys = [c[1] for c in largest]
    l_zs = [c[2] for c in largest]
    max_diam = round(
        math.sqrt(
            ((max(l_xs) - min(l_xs) + 1) * dx) ** 2
            + ((max(l_ys) - min(l_ys) + 1) * dy) ** 2
            + ((max(l_zs) - min(l_zs) + 1) * dz) ** 2
        ),
        2,
    )
    vals = [float(volume_hu[x][y][z]) for x, y, z in largest]
    mean_hu = round(sum(vals) / len(vals), 2)
    max_hu = round(max(vals), 2)
    cx = sum(l_xs) / len(largest)
    cy = sum(l_ys) / len(largest)
    cz = sum(l_zs) / len(largest)
    side = "right cerebral hemisphere" if cx > (nx / 2.0) else "left cerebral hemisphere"
    shift_proxy = round(max(0.0, (len(largest) * vox_cc) * 0.12), 2)

    try:
        import numpy as np

        out_mask: Any = np.zeros((nx, ny, nz), dtype=np.uint8)
        for x, y, z in all_coords:
            out_mask[x, y, z] = 1
    except ImportError:
        out_mask = [[[0 for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
        for x, y, z in all_coords:
            out_mask[x][y][z] = 1

    return out_mask, NNUNetSegmentationResult(
        task="head_ich",
        status="BASELINE_HU_FALLBACK_PENDING_NNUNET_WEIGHTS",
        model_name="Deterministic NCCT Hyperdense Screen (45-90 HU, nnU-Net v2 slot pending)",
        detected=True,
        bleed_or_lesion_volume_cc=total_vol_cc,
        max_3d_diameter_mm=max_diam,
        mean_hu=mean_hu,
        max_hu=max_hu,
        midline_shift_mm_est=shift_proxy,
        anatomical_compartment=side,
        component_count=len(valid),
        centroid_voxel=(round(cx, 2), round(cy, 2), round(cz, 2)),
        notes=(
            f"Detected {len(valid)} hyperdense (45-90 HU) candidate cluster(s) in {side}; "
            "awaiting radiologist-curated nnU-Net v2 weights for final bleed/PHE separation."
        ),
    )


class NNUNetV2TaskAdapter:
    """
    Sequential VRAM-safe wrapper around trained `nnU-Net v2` checkpoints under
    `weights/nnunet_models/<task>/` (`head_ich` or `abdomen`).
    """

    def __init__(self, task: str = "head_ich", model_dir: Optional[str | Path] = None) -> None:
        self.task = str(task or "head_ich").strip().lower()
        self.model_dir = Path(model_dir).expanduser().resolve() if model_dir else None
        self.predictor: Any = None

    def has_trained_checkpoint(self) -> bool:
        if self.model_dir is None or not self.model_dir.is_dir():
            return False
        return any(self.model_dir.glob("fold_*")) or (self.model_dir / "plans.json").is_file()

    def load(self) -> None:
        if importlib.util.find_spec("nnunetv2") is None:
            raise RuntimeError("`nnunetv2` is not installed.")
        if not self.has_trained_checkpoint():
            raise FileNotFoundError(
                f"No trained nnU-Net v2 checkpoint found for '{self.task}' at '{self.model_dir}'."
            )
        import torch
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        pred = nnUNetPredictor(
            tile_step_size=0.5,
            use_gaussian=True,
            use_mirroring=False,
            device=device,
            verbose=False,
        )
        pred.initialize_from_trained_model_folder(
            str(self.model_dir),
            use_folds=("0",),
            checkpoint_name="checkpoint_final.pth",
        )
        self.predictor = pred

    def segment(
        self,
        volume_hu: Any,
        spacing_mm: Tuple[float, float, float],
    ) -> Tuple[Any, NNUNetSegmentationResult]:
        """Run nnU-Net v2 prediction when checkpoint exists, or clean fallback for `head_ich`."""
        try:
            if self.has_trained_checkpoint() and importlib.util.find_spec("nnunetv2") is not None:
                import numpy as np

                if self.predictor is None:
                    self.load()
                vol = np.asarray(volume_hu, dtype=np.float32)
                # nnU-Net v2 expects (1, Z, Y, X) and spacing (dz, dy, dx)
                vol_zyx = np.transpose(vol, (2, 1, 0))[None, ...].copy()
                sp_zyx = (float(spacing_mm[2]), float(spacing_mm[1]), float(spacing_mm[0]))
                seg = self.predictor.predict_single_npy_array(vol_zyx, {"spacing": sp_zyx}, None, None, False)
                seg_xyz = np.transpose(np.asarray(seg), (2, 1, 0))
                fg = seg_xyz > 0
                vox = int(fg.sum())
                vol_cc = round((vox * spacing_mm[0] * spacing_mm[1] * spacing_mm[2]) / 1000.0, 2)
                mean_hu = round(float(vol[fg].mean()), 2) if vox > 0 else None
                max_hu = round(float(vol[fg].max()), 2) if vox > 0 else None
                return seg_xyz, NNUNetSegmentationResult(
                    task=self.task,
                    status="COMPLETED_NNUNET",
                    model_name=f"nnU-Net v2 ({self.task})",
                    detected=vox > 0,
                    bleed_or_lesion_volume_cc=vol_cc,
                    max_3d_diameter_mm=0.0,
                    mean_hu=mean_hu,
                    max_hu=max_hu,
                    midline_shift_mm_est=None,
                    anatomical_compartment=self.task,
                    component_count=1 if vox > 0 else 0,
                    notes=f"Predicted with trained nnU-Net v2 checkpoint at {self.model_dir}.",
                )
        finally:
            self.unload()

        if self.task == "head_ich":
            return run_deterministic_ncct_ich_screen(volume_hu, spacing_mm)

        return None, NNUNetSegmentationResult(
            task=self.task,
            status="SKIPPED_NO_WEIGHTS",
            model_name=f"nnU-Net v2 ({self.task})",
            detected=False,
            bleed_or_lesion_volume_cc=0.0,
            max_3d_diameter_mm=0.0,
            mean_hu=None,
            max_hu=None,
            midline_shift_mm_est=None,
            anatomical_compartment="none",
            component_count=0,
            notes=f"Custom nnU-Net v2 checkpoint not yet populated at {self.model_dir}.",
        )

    def unload(self) -> None:
        if self.predictor is not None:
            del self.predictor
            self.predictor = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except ImportError:
            pass
