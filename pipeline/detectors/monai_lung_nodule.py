"""
MONAI `lung_nodule_ct_detection` Native-Resolution 3D Detector (`pipeline/detectors/monai_lung_nodule.py`).

Enforces OmniRad SI v4.0 Sprint 2 guardrails:
  1. Crops the lung ROI strictly from the **disk-backed native-resolution memmap**
     (`compute_organ_coarse_bbox` -> `coarse_to_native_bbox(..., pad_mm=12.0)` -> `extract_native_roi_crop`).
     Never runs nodule detection on the global `2.0 mm` coarse atlas.
  2. Maps crop-local 3D box detections back to BOTH native and coarse coordinates via
     `native_to_coarse_bbox` / `native_to_coarse_voxel`.
  3. Computes deterministic HU stats (`mean_hu`, `std_hu`), 3D diameter (`mm`), and ellipsoid
     volume (`cc`) directly from the native-resolution crop voxels.
  4. Emits explicit `UnableToAssessFlag` records (never crashes or silently reports normal) when
     lungs are out-of-FOV, native memmap is missing, or bundle weights are unavailable.
  5. Calls `unload()` + `release_cuda_memory()` + `memory_release_cb` in `finally:`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from pipeline.detectors.base import Base3DDetector, DetectorRunOutput, make_finding_id
from pipeline.ingest_preprocess import extract_native_roi_crop
from pipeline.schemas import (
    CalibratedConfidence,
    CandidateFinding,
    NativeVolumeRef,
    UnableToAssessFlag,
    coarse_to_native_bbox,
    native_to_coarse_bbox,
    native_to_coarse_voxel,
)
from pipeline.segment_measure import compute_organ_coarse_bbox


DEFAULT_LUNG_ORGAN_IDS: Tuple[int, ...] = (11, 12)  # lung_right, lung_left


def _crop_shape_3d(crop_hu: Any) -> Tuple[int, int, int]:
    shape = getattr(crop_hu, "shape", None)
    if shape is not None and len(shape) == 3:
        return (int(shape[0]), int(shape[1]), int(shape[2]))
    nx = len(crop_hu) if crop_hu else 0
    ny = len(crop_hu[0]) if nx else 0
    nz = len(crop_hu[0][0]) if ny else 0
    return (nx, ny, nz)


def _compute_crop_box_hu_stats(
    crop_hu: Any,
    local_bbox: Tuple[int, int, int, int, int, int],
) -> Tuple[Optional[float], Optional[float]]:
    x0, x1, y0, y1, z0, z1 = local_bbox
    try:
        import numpy as np

        sub = np.asarray(crop_hu[x0 : x1 + 1, y0 : y1 + 1, z0 : z1 + 1], dtype=np.float32)
        if sub.size == 0:
            return None, None
        return round(float(np.mean(sub)), 2), round(float(np.std(sub)), 2)
    except ImportError:
        vals: List[float] = []
        for x in range(x0, x1 + 1):
            for y in range(y0, y1 + 1):
                for z in range(z0, z1 + 1):
                    vals.append(float(crop_hu[x][y][z]))
        if not vals:
            return None, None
        mean_v = sum(vals) / len(vals)
        var_v = sum((v - mean_v) ** 2 for v in vals) / len(vals)
        return round(mean_v, 2), round(math.sqrt(var_v), 2)


def _detect_side_label(cx_local: float, crop_nx: int) -> str:
    # RAS orientation: X+ is Right, X- is Left
    return "right lung" if cx_local >= (crop_nx / 2.0) else "left lung"


class MonaiLungNodule3DDetector(Base3DDetector):
    """Pluggable wrapper for MONAI `lung_nodule_ct_detection` RetinaNet 3D on native lung crops."""

    name = "monai_lung_nodule_ct_detection"
    target_region = "thorax_breast_axilla"
    requires_native_res = True

    def __init__(
        self,
        bundle_dir: Optional[str | Path] = None,
        score_threshold: float = 0.25,
        pad_mm: float = 12.0,
        infer_crop_fn: Optional[Callable[[Any, Tuple[float, float, float]], List[Dict[str, Any]]]] = None,
    ) -> None:
        self.bundle_dir = Path(bundle_dir).expanduser().resolve() if bundle_dir else None
        self.score_threshold = float(score_threshold)
        self.pad_mm = float(pad_mm)
        self._infer_crop_fn = infer_crop_fn
        self._model: Any = None

    def _has_bundle_weights(self) -> bool:
        if self.bundle_dir is None or not self.bundle_dir.is_dir():
            return False
        for rel in ("models/model.pt", "models/model.ts", "models/model.pth"):
            if (self.bundle_dir / rel).is_file():
                return True
        return any(self.bundle_dir.rglob("*.pt"))

    def is_available(self) -> bool:
        return (self._infer_crop_fn is not None) or self._has_bundle_weights()

    def unload(self) -> None:
        self._model = None
        super().unload()

    def _run_bundle_inference(
        self,
        crop_hu: Any,
        spacing_mm: Tuple[float, float, float],
    ) -> List[Dict[str, Any]]:
        """
        Run either the injected `infer_crop_fn` (used in unit tests / custom runners) or the
        MONAI RetinaNet bundle checkpoint on the native-resolution lung ROI crop.
        Expected return format per detection dict:
          `{"bbox_xyz_local": (x0, x1, y0, y1, z0, z1), "score": float, "label": str}`
        """
        if self._infer_crop_fn is not None:
            return list(self._infer_crop_fn(crop_hu, spacing_mm) or [])
        raise RuntimeError(
            "MONAI `lung_nodule_ct_detection` runtime requires a local RetinaNet bundle loader "
            "or `infer_crop_fn`; emitting UNABLE_TO_ASSESS instead of speculative output."
        )

    def detect(
        self,
        native_ref: Optional[NativeVolumeRef],
        organ_label_map_coarse: Optional[Any],
        coarse_affine: Optional[Sequence[Sequence[float]]] = None,
        coarse_shape_xyz: Optional[Tuple[int, int, int]] = None,
        context: Optional[Dict[str, Any]] = None,
        memory_release_cb: Optional[Callable[[str], Any]] = None,
    ) -> DetectorRunOutput:
        try:
            if native_ref is None or not Path(native_ref.memmap_path).is_file():
                flag = UnableToAssessFlag(
                    region=self.target_region,
                    reason_code="LOW_SLICE_RESOLUTION",
                    detail="Native-resolution memmap volume unavailable; skipped native lung nodule detector.",
                    affected_findings=("lung nodule",),
                    mitigation_note="Run with dual-resolution enabled (`--dual-res`) to preserve ~1 mm lung detail.",
                )
                return DetectorRunOutput(
                    detector_name=self.name,
                    status="UNABLE_TO_ASSESS",
                    unable_flags=(flag,),
                )

            lung_coarse_bbox = compute_organ_coarse_bbox(organ_label_map_coarse, DEFAULT_LUNG_ORGAN_IDS)
            if lung_coarse_bbox is None:
                flag = UnableToAssessFlag(
                    region=self.target_region,
                    reason_code="OUT_OF_FOV",
                    detail="No lung parenchyma (IDs 11/12) segmented in field of view.",
                    affected_findings=("lung nodule", "lung tumor"),
                    mitigation_note="Confirm whether thorax is included in scan coverage.",
                )
                return DetectorRunOutput(
                    detector_name=self.name,
                    status="UNABLE_TO_ASSESS",
                    unable_flags=(flag,),
                )

            if not self.is_available():
                flag = UnableToAssessFlag(
                    region=self.target_region,
                    reason_code="MODEL_WEIGHTS_UNAVAILABLE",
                    detail=(
                        f"MONAI lung_nodule_ct_detection bundle weights not found"
                        + (f" at '{self.bundle_dir}'" if self.bundle_dir else "")
                        + "."
                    ),
                    affected_findings=("lung nodule",),
                    mitigation_note="Download MONAI lung_nodule_ct_detection bundle into weights/monai_bundles/.",
                )
                return DetectorRunOutput(
                    detector_name=self.name,
                    status="UNABLE_TO_ASSESS",
                    unable_flags=(flag,),
                    metadata={"lung_coarse_bbox": list(lung_coarse_bbox)},
                )

            eff_coarse_aff = coarse_affine if coarse_affine is not None else native_ref.affine_4x4
            if coarse_shape_xyz is None and organ_label_map_coarse is not None:
                coarse_shape_xyz = _crop_shape_3d(organ_label_map_coarse)

            lung_native_bbox = coarse_to_native_bbox(
                bbox_coarse=lung_coarse_bbox,
                coarse_affine=eff_coarse_aff,
                native_affine=native_ref.affine_4x4,
                native_shape_xyz=native_ref.shape_xyz,
                pad_mm=self.pad_mm,
                native_spacing_mm=native_ref.spacing_mm,
            )
            crop_info = extract_native_roi_crop(native_ref, lung_native_bbox, pad_mm=0.0)
            crop_hu = crop_info["crop_hu"]
            cx0, _, cy0, _, cz0, _ = crop_info["crop_bbox_xyz"]
            crop_nx, crop_ny, crop_nz = crop_info["crop_shape_xyz"]
            dx, dy, dz = crop_info["spacing_mm"]

            raw_dets = self._run_bundle_inference(crop_hu, (dx, dy, dz))
            candidates: List[CandidateFinding] = []

            for idx, det in enumerate(raw_dets, start=1):
                if not isinstance(det, dict):
                    continue
                score = float(det.get("score", 0.0))
                if score < self.score_threshold:
                    continue
                lb = det.get("bbox_xyz_local")
                if not lb or len(lb) != 6:
                    continue
                lx0 = max(0, min(crop_nx - 1, int(lb[0])))
                lx1 = max(lx0, min(crop_nx - 1, int(lb[1])))
                ly0 = max(0, min(crop_ny - 1, int(lb[2])))
                ly1 = max(ly0, min(crop_ny - 1, int(lb[3])))
                lz0 = max(0, min(crop_nz - 1, int(lb[4])))
                lz1 = max(lz0, min(crop_nz - 1, int(lb[5])))

                nat_bbox = (cx0 + lx0, cx0 + lx1, cy0 + ly0, cy0 + ly1, cz0 + lz0, cz0 + lz1)
                nat_cent = (
                    round((nat_bbox[0] + nat_bbox[1]) / 2.0, 2),
                    round((nat_bbox[2] + nat_bbox[3]) / 2.0, 2),
                    round((nat_bbox[4] + nat_bbox[5]) / 2.0, 2),
                )
                peak_z_nat = int(round(nat_cent[2]))

                crs_bbox = (
                    native_to_coarse_bbox(nat_bbox, native_ref.affine_4x4, eff_coarse_aff, coarse_shape_xyz)
                    if coarse_shape_xyz is not None
                    else None
                )
                crs_cent = (
                    native_to_coarse_voxel(nat_cent, native_ref.affine_4x4, eff_coarse_aff)
                    if coarse_shape_xyz is not None
                    else None
                )
                peak_z_crs = int(round(crs_cent[2])) if crs_cent is not None else None

                sx_mm = (lx1 - lx0 + 1) * dx
                sy_mm = (ly1 - ly0 + 1) * dy
                sz_mm = (lz1 - lz0 + 1) * dz
                axes_desc = tuple(round(a, 2) for a in sorted((sx_mm, sy_mm, sz_mm), reverse=True))
                max_diam = axes_desc[0]
                # Ellipsoid volume approximation in cc from 3D bounding axes
                ellip_vol_cc = round((math.pi / 6.0) * sx_mm * sy_mm * sz_mm / 1000.0, 4)

                mean_hu, std_hu = _compute_crop_box_hu_stats(crop_hu, (lx0, lx1, ly0, ly1, lz0, lz1))
                side = _detect_side_label((lx0 + lx1) / 2.0, crop_nx)
                rz_rel = ((lz0 + lz1) / 2.0) / max(float(crop_nz - 1), 1.0)
                zone = "upper zone" if rz_rel >= 0.67 else ("lower zone" if rz_rel <= 0.33 else "mid zone")
                location = f"{side} ({zone})"

                candidates.append(
                    CandidateFinding(
                        finding_id=make_finding_id(self.target_region, "lung nodule", peak_z_nat, idx),
                        region=self.target_region,
                        series_uid=native_ref.series_uid,
                        source_detector=self.name,
                        finding_type="lung nodule",
                        anatomical_location=location,
                        bbox_xyz_coarse=crs_bbox,
                        bbox_xyz_native=nat_bbox,
                        centroid_xyz_native=nat_cent,
                        peak_z_native=peak_z_nat,
                        peak_z_coarse=peak_z_crs,
                        max_3d_diameter_mm=max_diam,
                        axis_dimensions_mm=axes_desc,  # type: ignore[arg-type]
                        volume_cc=ellip_vol_cc,
                        mean_hu=mean_hu,
                        std_hu=std_hu,
                        hu_delta_vs_parenchyma=(
                            round(mean_hu - (-820.0), 2) if mean_hu is not None else None
                        ),
                        raw_score=round(score, 4),
                        calibrated_confidence=CalibratedConfidence(raw_score=round(score, 4)),
                        metadata={
                            "native_spacing_mm": list(native_ref.spacing_mm),
                            "crop_bbox_xyz_native": list(crop_info["crop_bbox_xyz"]),
                            "source_space": "native_memmap_roi",
                        },
                    )
                )

            return DetectorRunOutput(
                detector_name=self.name,
                status="COMPLETED",
                candidates=tuple(candidates),
                metadata={
                    "lung_coarse_bbox": list(lung_coarse_bbox),
                    "lung_native_bbox": list(lung_native_bbox),
                    "crop_shape_xyz": list(crop_info["crop_shape_xyz"]),
                    "native_spacing_mm": list(native_ref.spacing_mm),
                },
            )
        except Exception as exc:
            flag = UnableToAssessFlag(
                region=self.target_region,
                reason_code="MODEL_WEIGHTS_UNAVAILABLE",
                detail=f"MONAI lung_nodule_ct_detection execution failed ({type(exc).__name__}: {exc}).",
                affected_findings=("lung nodule",),
            )
            return DetectorRunOutput(
                detector_name=self.name,
                status="UNABLE_TO_ASSESS",
                unable_flags=(flag,),
                metadata={"error": f"{type(exc).__name__}: {exc}"},
            )
        finally:
            self.unload()
            if memory_release_cb is not None:
                memory_release_cb(f"after_{self.name}")
