"""
Decoupled Stage 1 — Full-Volume Anatomical Localization & Atlas Fusion (`pipeline/stage1_anatomy.py`, v3.0).

Orchestrates MONAI WholeBody CT (`wholeBody_ct_segmentation`) AND optional VISTA-3D CT
(`nvidia/NV-Segment-CT`) sequentially, fuses their masks into a unified canonical 3D
Anatomical Atlas (liver, spleen, kidneys, pancreas, gallbladder, stomach, bladder, lungs,
heart, aorta, IVC, portal vein, spine, sacrum), computes deterministic organ morphometry
and HU biomarkers (`organ_panel.json`), and emits the `stage1_anatomy.json` contract.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pipeline.adapters.vista3d_adapter import VISTA3D_CT_CLASS_TO_CANONICAL
from pipeline.hu_biomarkers import (
    DEFAULT_ORGAN_ID_TO_NAME,
    extract_multi_organ_biomarker_panel,
)


def _get_shape_3d(arr: Any) -> Tuple[int, int, int]:
    if hasattr(arr, "shape"):
        return (int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2]))
    nx = len(arr)
    ny = len(arr[0]) if nx else 0
    nz = len(arr[0][0]) if ny else 0
    return (nx, ny, nz)


def align_label_map_nearest_neighbor(
    label_map: Optional[Any],
    target_shape: Tuple[int, int, int],
) -> Tuple[Optional[Any], Dict[str, Any]]:
    """
    Align an integer 3D segmentation label map to `target_shape` via center-aligned
    nearest-neighbor (`order=0`) resampling, preserving exact discrete organ IDs
    without interpolation artifacts.
    """
    if label_map is None:
        return None, {
            "aligned": False,
            "original_shape": None,
            "aligned_shape": list(target_shape),
            "method": "none",
        }

    orig_shape = _get_shape_3d(label_map)
    tgt = (int(target_shape[0]), int(target_shape[1]), int(target_shape[2]))
    if orig_shape == tgt:
        return label_map, {
            "aligned": False,
            "original_shape": list(orig_shape),
            "aligned_shape": list(tgt),
            "method": "exact_match",
        }

    if any(s <= 0 for s in orig_shape) or any(t <= 0 for t in tgt):
        raise ValueError(f"Cannot align empty label_map shape {orig_shape} -> {tgt}.")

    def _center_indices(src_n: int, dst_n: int) -> List[int]:
        out: List[int] = []
        scale = src_n / float(dst_n)
        for i in range(dst_n):
            idx = int(round((i + 0.5) * scale - 0.5))
            if idx < 0:
                idx = 0
            elif idx >= src_n:
                idx = src_n - 1
            out.append(idx)
        return out

    try:
        import numpy as np

        arr = np.asarray(label_map, dtype=np.int32)
        idx_0 = np.clip(
            np.round((np.arange(tgt[0]) + 0.5) * (orig_shape[0] / float(tgt[0])) - 0.5).astype(np.int64),
            0,
            orig_shape[0] - 1,
        )
        idx_1 = np.clip(
            np.round((np.arange(tgt[1]) + 0.5) * (orig_shape[1] / float(tgt[1])) - 0.5).astype(np.int64),
            0,
            orig_shape[1] - 1,
        )
        idx_2 = np.clip(
            np.round((np.arange(tgt[2]) + 0.5) * (orig_shape[2] / float(tgt[2])) - 0.5).astype(np.int64),
            0,
            orig_shape[2] - 1,
        )
        aligned = arr[np.ix_(idx_0, idx_1, idx_2)].astype(np.int32, copy=False)
    except ImportError:
        ix = _center_indices(orig_shape[0], tgt[0])
        iy = _center_indices(orig_shape[1], tgt[1])
        iz = _center_indices(orig_shape[2], tgt[2])
        aligned = [
            [
                [int(label_map[x_i][y_i][z_i]) for z_i in iz]
                for y_i in iy
            ]
            for x_i in ix
        ]

    print(
        f"[Stage 1] Aligned organ label map {orig_shape} -> {tgt} via nearest_neighbor_order0."
    )
    return aligned, {
        "aligned": True,
        "original_shape": list(orig_shape),
        "aligned_shape": list(tgt),
        "method": "nearest_neighbor_order0",
    }


def merge_canonical_organ_atlases(
    primary_atlas: Optional[Any],
    fallback_atlas: Optional[Any],
    breast_atlas: Optional[Any] = None,
    target_shape: Optional[Tuple[int, int, int]] = None,
) -> Optional[Any]:
    """
    Safely merge canonical organ atlases (`1..18` + `breast_left=19`/`breast_right=20`):
      - Aligns each non-`None` atlas to `target_shape` via nearest-neighbor (`order=0`).
      - Starts from `primary_atlas` (e.g., TotalSegmentator `total`).
      - Fills ONLY background (`0`) voxels from `fallback_atlas` (e.g., MONAI WholeBody CT).
      - Finally fills ONLY remaining background (`0`) voxels from `breast_atlas` (IDs `19`/`20`),
        guaranteeing breasts never overwrite lung/liver/heart/rib/spine IDs.
    Supports both NumPy arrays and pure-Python nested 3D lists.
    """
    ref_atlas = primary_atlas if primary_atlas is not None else (
        fallback_atlas if fallback_atlas is not None else breast_atlas
    )
    if ref_atlas is None:
        return None
    eff_shape = tuple(int(s) for s in (target_shape or _get_shape_3d(ref_atlas)))

    p_al, _ = align_label_map_nearest_neighbor(primary_atlas, eff_shape) if primary_atlas is not None else (None, {})
    f_al, _ = align_label_map_nearest_neighbor(fallback_atlas, eff_shape) if fallback_atlas is not None else (None, {})
    b_al, _ = align_label_map_nearest_neighbor(breast_atlas, eff_shape) if breast_atlas is not None else (None, {})

    try:
        import numpy as np

        merged = (
            np.asarray(p_al, dtype=np.int32).copy()
            if p_al is not None
            else np.zeros(eff_shape, dtype=np.int32)
        )
        if f_al is not None:
            fb = np.asarray(f_al, dtype=np.int32)
            fill_fb = (merged == 0) & (fb > 0)
            if fill_fb.any():
                merged[fill_fb] = fb[fill_fb]
        if b_al is not None:
            br = np.asarray(b_al, dtype=np.int32)
            fill_br = (merged == 0) & ((br == 19) | (br == 20))
            if fill_br.any():
                merged[fill_br] = br[fill_br]
        return merged
    except ImportError:
        nx, ny, nz = eff_shape
        merged_py = [[[0 for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
        for x in range(nx):
            for y in range(ny):
                for z in range(nz):
                    val = int(p_al[x][y][z]) if p_al is not None else 0
                    if val == 0 and f_al is not None:
                        val = int(f_al[x][y][z])
                    if val == 0 and b_al is not None:
                        bv = int(b_al[x][y][z])
                        if bv in (19, 20):
                            val = bv
                    merged_py[x][y][z] = val
        return merged_py


def fuse_anatomical_atlases(
    monai_label_map: Optional[Any],
    vista3d_label_map: Optional[Any] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Fuse overlapping MONAI WholeBody CT canonical masks and VISTA-3D CT masks into a
    unified canonical 3D anatomical atlas (`DEFAULT_ORGAN_ID_TO_NAME`). MONAI takes
    precedence on non-zero canonical voxels; VISTA-3D fills gaps and uncovered organs.
    Works with both NumPy arrays and pure-Python nested 3D lists.
    """
    if monai_label_map is None and vista3d_label_map is None:
        return None, {"fusion_mode": "NONE", "models_fused": []}

    if monai_label_map is not None and vista3d_label_map is None:
        return monai_label_map, {"fusion_mode": "MONAI_ONLY", "models_fused": ["MONAI wholeBody_ct_segmentation"]}

    try:
        import numpy as np

        if monai_label_map is not None:
            fused = np.asarray(monai_label_map, dtype=np.int32).copy()
        else:
            fused = np.zeros_like(np.asarray(vista3d_label_map, dtype=np.int32))

        if vista3d_label_map is not None:
            v_arr = np.asarray(vista3d_label_map, dtype=np.int32)
            if v_arr.shape == fused.shape:
                for v_id, canon_id in VISTA3D_CT_CLASS_TO_CANONICAL.items():
                    fill_mask = (fused == 0) & (v_arr == int(v_id))
                    if fill_mask.any():
                        fused[fill_mask] = int(canon_id)

        present_ids = sorted(int(x) for x in np.unique(fused) if int(x) > 0)
        models = ["MONAI wholeBody_ct_segmentation"] if monai_label_map is not None else []
        if vista3d_label_map is not None:
            models.append("NVIDIA VISTA-3D CT (nvidia/NV-Segment-CT)")
        return fused, {
            "fusion_mode": "DUAL_ATLAS_FUSION" if len(models) == 2 else models[0],
            "models_fused": models,
            "canonical_organs_present": [
                DEFAULT_ORGAN_ID_TO_NAME.get(oid, f"organ_{oid}") for oid in present_ids
            ],
        }
    except ImportError:
        nx, ny, nz = _get_shape_3d(monai_label_map or vista3d_label_map)
        fused_py = [[[0 for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
        for x in range(nx):
            for y in range(ny):
                for z in range(nz):
                    m_val = int(monai_label_map[x][y][z]) if monai_label_map is not None else 0
                    if m_val > 0:
                        fused_py[x][y][z] = m_val
                    elif vista3d_label_map is not None:
                        v_val = int(vista3d_label_map[x][y][z])
                        fused_py[x][y][z] = VISTA3D_CT_CLASS_TO_CANONICAL.get(v_val, 0)
        models = ["MONAI wholeBody_ct_segmentation"] if monai_label_map is not None else []
        if vista3d_label_map is not None:
            models.append("NVIDIA VISTA-3D CT")
        return fused_py, {
            "fusion_mode": "DUAL_ATLAS_FUSION" if len(models) == 2 else (models[0] if models else "NONE"),
            "models_fused": models,
        }


def run_stage1_anatomy(
    volume_hu: Any,
    spacing_mm: Tuple[float, float, float],
    monai_label_map: Optional[Any] = None,
    vista3d_label_map: Optional[Any] = None,
    study_metadata: Optional[Dict[str, Any]] = None,
    output_json_path: Optional[str | Path] = None,
    phase_hu_volumes: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Execute Stage 1 anatomical atlas fusion & deterministic multi-organ HU biomarker extraction.
    Returns both the `fused_atlas` (in memory under key `_atlas_mask_xyz` for Stage 2/3, stripped
    from JSON persistence) and the full `stage1_anatomy.json` contract.
    """
    target_shape = _get_shape_3d(volume_hu)
    aligned_monai, monai_align_info = align_label_map_nearest_neighbor(monai_label_map, target_shape)
    aligned_vista, vista_align_info = align_label_map_nearest_neighbor(vista3d_label_map, target_shape)

    fused_atlas, fusion_info = fuse_anatomical_atlases(aligned_monai, aligned_vista)
    if fused_atlas is not None and _get_shape_3d(fused_atlas) != target_shape:
        fused_atlas, extra_align = align_label_map_nearest_neighbor(fused_atlas, target_shape)
        grid_alignment = extra_align
    else:
        grid_alignment = (
            monai_align_info
            if aligned_monai is not None
            else (vista_align_info if aligned_vista is not None else monai_align_info)
        )
    fusion_info = {**fusion_info, "grid_alignment": grid_alignment}

    if fused_atlas is not None:
        meta = study_metadata if isinstance(study_metadata, dict) else {}
        organ_panel = extract_multi_organ_biomarker_panel(
            volume_hu=volume_hu,
            organ_label_map=fused_atlas,
            spacing_mm=spacing_mm,
            series_description=meta.get("series_description"),
            study_description=meta.get("study_description"),
            region=str(meta.get("region") or "abdomen"),
            phase_hu_volumes=phase_hu_volumes,
        )
    else:
        organ_panel = {
            "status": "SKIPPED_NO_ATLAS",
            "detected_contrast_phase": "indeterminate",
            "organs": {},
            "urinary_bladder_context": {},
            "diffuse_disease_flags": [],
            "cyst_findings": [],
            "bone_screen_flags": [],
            "chest_screen_flags": [],
        }

    organs = organ_panel.get("organs", {}) if isinstance(organ_panel, dict) else {}
    lung_vol_cc = 0.0
    for lung_key in ("lung_right", "lung_left"):
        if lung_key in organs and isinstance(organs[lung_key], dict):
            lung_vol_cc += float(organs[lung_key].get("volume_cc") or 0.0)
    lung_vol_cc = round(lung_vol_cc, 2)

    contract = {
        "schema_version": "3.1.1",
        "stage": "stage1_anatomy",
        "status": organ_panel.get("status", "COMPLETED"),
        "fusion_info": fusion_info,
        "grid_alignment": grid_alignment,
        "detected_contrast_phase": organ_panel.get("detected_contrast_phase", "indeterminate"),
        "contrast_phase_evidence": organ_panel.get("contrast_phase_evidence", ""),
        "lung_volume_cc": lung_vol_cc,
        "organs": organs,
        "urinary_bladder_context": organ_panel.get("urinary_bladder_context", {}),
        "diffuse_disease_flags": organ_panel.get("diffuse_disease_flags", []),
        "cyst_findings": organ_panel.get("cyst_findings", []),
        "bone_screen_flags": organ_panel.get("bone_screen_flags", []),
        "chest_screen_flags": organ_panel.get("chest_screen_flags", []),
        "extravesical_fluid_screen": organ_panel.get("extravesical_fluid_screen", {}),
        "organ_panel": organ_panel,
    }

    if output_json_path is not None:
        dest = Path(output_json_path).expanduser().resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(contract, indent=2), encoding="utf-8")

    return {**contract, "_fused_atlas": fused_atlas}
