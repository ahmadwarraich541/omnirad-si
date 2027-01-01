"""
Commercial-Clean TotalSegmentator Adapter (`pipeline/adapters/totalsegmentator_adapter.py`, v3.1).

Strictly restricted to the **Apache-2.0 licensed `total` task** (104/117 whole-body CT classes).
Explicitly blocks any non-commercial / academic-license TotalSegmentator subtasks
(`tissue_types`, `heartchambers_highres`, `appendicular_bones`, `craniofacial_structures`, etc.)
and falls back cleanly to MONAI `wholeBody_ct_segmentation` when `totalsegmentator` is absent.
"""

from __future__ import annotations

import gc
import importlib.util
import inspect
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from config.paths import load_config
from pipeline.hu_biomarkers import DEFAULT_ORGAN_ID_TO_NAME
from pipeline.schemas import UnableToAssessFlag
from pipeline.stage1_anatomy import align_label_map_nearest_neighbor


ALLOWED_COMMERCIAL_TOTALSEG_TASKS = frozenset({"total", "breasts"})
ALLOWED_TOTALSEG_TASKS = ALLOWED_COMMERCIAL_TOTALSEG_TASKS  # v4.0 alias

BREAST_SUBTASK_NAME_TO_CANONICAL: Dict[str, int] = {
    "breast_left": 19,
    "left_breast": 19,
    "breast_right": 20,
    "right_breast": 20,
}

# Representative TotalSegmentator `total` v2 organ ID -> canonical pipeline organ ID
TOTALSEG_TOTAL_TO_CANONICAL: Dict[int, int] = {
    1: 2,   # spleen
    2: 3,   # kidney_right
    3: 4,   # kidney_left
    4: 6,   # gallbladder
    5: 1,   # liver
    6: 7,   # stomach
    7: 5,   # pancreas
    10: 11, # lung_upper_lobe_left -> mapped cleanly below
    52: 8,  # aorta
    54: 9,  # inferior_vena_cava
    55: 10, # portal_vein_and_splenic_vein
    21: 16, # urinary_bladder
}


def validate_totalsegmentator_task(task: str) -> str:
    """Enforce strictly approved `task` allowlist (`total`, `breasts`); block all other subtasks."""
    t_norm = str(task or "total").strip().lower()
    if t_norm not in ALLOWED_COMMERCIAL_TOTALSEG_TASKS:
        raise PermissionError(
            f"TotalSegmentator task '{task}' is blocked in production. "
            f"Permitted tasks: {sorted(ALLOWED_COMMERCIAL_TOTALSEG_TASKS)}."
        )
    return t_norm


def should_enable_breasts_subtask(
    module: str,
    region: str = "",
    clinical_indication: str = "",
    enable_breasts_override: Optional[bool] = None,
) -> bool:
    """
    Auto-enable TotalSegmentator `breasts` subtask when `module == "cap"` or breast/oncology
    context is present, overridable explicitly via `--enable-breasts` / `--disable-breasts`.
    """
    if enable_breasts_override is not None:
        return bool(enable_breasts_override)
    mod_n = str(module or "").strip().lower()
    if mod_n == "head_ich":
        return False
    if mod_n == "cap":
        return True
    reg_n = str(region or "").strip().lower()
    if reg_n in {"thorax_breast_axilla", "cap"}:
        return True
    ind_n = str(clinical_indication or "").strip().lower()
    return any(tok in ind_n for tok in ("breast", "mamm", "mastectomy", "axill", "ca breast", "oncolog"))


class TotalSegmentatorAdapter:
    """
    Sequential wrapper for Apache-2.0 `totalsegmentator` (`task='total'` ONLY) at locked
    full 1.5 mm clinical resolution (`fast=False`, single-threaded resampling/saving).
    """

    def __init__(
        self,
        task: str = "total",
        fast: bool = False,
        weights_dir: Optional[str | Path] = None,
        nr_thr_resamp: int = 1,
        nr_thr_saving: int = 1,
    ) -> None:
        self.task = validate_totalsegmentator_task(task)
        if bool(fast):
            raise ValueError(
                "fast=True is forbidden in v3.1.2 zero-compromise clinical mode; "
                "full 1.5 mm resolution (fast=False) is mandatory."
            )
        self.fast = False
        self.nr_thr_resamp = max(1, int(nr_thr_resamp))
        self.nr_thr_saving = max(1, int(nr_thr_saving))
        self.weights_dir = Path(weights_dir).expanduser().resolve() if weights_dir else None

    @staticmethod
    def is_installed() -> bool:
        return importlib.util.find_spec("totalsegmentator") is not None

    def _resolve_totalseg_home(self) -> Path:
        """
        Resolve persistent `TOTALSEG_HOME_DIR` (Drive `<weights_root>/totalsegmentator` when
        configured) and export it BEFORE importing `totalsegmentator` so weights cache on Drive.
        """
        if self.weights_dir is not None:
            ts_home = self.weights_dir
        elif os.environ.get("TOTALSEG_HOME_DIR", "").strip():
            ts_home = Path(os.environ["TOTALSEG_HOME_DIR"]).expanduser().resolve()
        else:
            ts_home = load_config(apply_env=False).weights.totalsegmentator_weights_dir
        ts_home.mkdir(parents=True, exist_ok=True)
        os.environ["TOTALSEG_HOME_DIR"] = str(ts_home)
        return ts_home

    def segment_nifti(
        self,
        input_nifti_path: str | Path,
        output_label_nifti_path: str | Path,
        target_shape: Optional[Tuple[int, int, int]] = None,
    ) -> Tuple[Optional[Any], Dict[str, Any]]:
        validate_totalsegmentator_task(self.task)
        ts_home = self._resolve_totalseg_home()
        if not self.is_installed():
            return None, {
                "status": "SKIPPED_NOT_INSTALLED",
                "task": self.task,
                "fast": False,
                "nr_thr_resamp": self.nr_thr_resamp,
                "nr_thr_saving": self.nr_thr_saving,
                "totalseg_home_dir": str(ts_home),
                "reason": "`TotalSegmentator` package is not installed; using MONAI WholeBody CT fallback.",
            }
        out_img = None
        nib_img = None
        arr = None
        try:
            import nibabel as nib
            import numpy as np

            device = "cpu"
            torch_mod = None
            try:
                import torch

                torch_mod = torch
                if torch.cuda.is_available():
                    device = "gpu"
            except ImportError:
                device = "cpu"

            from totalsegmentator.python_api import totalsegmentator

            ts_kwargs: Dict[str, Any] = {
                "input": str(input_nifti_path),
                "output": str(output_label_nifti_path),
                "task": self.task,
                "fast": False,
                "device": device,
                "quiet": True,
            }
            ts_sig = inspect.signature(totalsegmentator)
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in ts_sig.parameters.values())
            if has_var_kw or "nr_thr_resamp" in ts_sig.parameters:
                ts_kwargs["nr_thr_resamp"] = self.nr_thr_resamp
            if has_var_kw or "nr_thr_saving" in ts_sig.parameters:
                ts_kwargs["nr_thr_saving"] = self.nr_thr_saving

            out_img = totalsegmentator(**ts_kwargs)
            if hasattr(out_img, "dataobj"):
                arr = np.asarray(out_img.dataobj, dtype=np.int32)
            else:
                nib_img = nib.load(str(output_label_nifti_path))
                arr = np.asarray(nib_img.dataobj, dtype=np.int32)

            # Map common `total` IDs to canonical pipeline organ panel IDs
            canon = np.zeros_like(arr, dtype=np.int32)
            for ts_id, c_id in TOTALSEG_TOTAL_TO_CANONICAL.items():
                m = arr == ts_id
                if m.any():
                    canon[m] = c_id
            # Right lung lobes (13, 14, 15 in TS v2) / Left lung lobes (10, 11, 12 in TS v2)
            for lid in (10, 11, 12):
                canon[arr == lid] = 12  # lung_left
            for rid in (13, 14, 15):
                canon[arr == rid] = 11  # lung_right

            # Immediately drop intermediate NIfTI/numpy objects to reclaim CPU RAM
            del out_img, nib_img, arr
            out_img, nib_img, arr = None, None, None
            gc.collect()
            if torch_mod is not None and torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()

            orig_shape = tuple(int(s) for s in canon.shape)
            align_meta: Dict[str, Any] = {
                "aligned": False,
                "original_shape": list(orig_shape),
                "aligned_shape": list(orig_shape),
            }
            if target_shape is not None and orig_shape != tuple(int(s) for s in target_shape):
                canon, align_meta = align_label_map_nearest_neighbor(canon, target_shape)

            return canon, {
                "status": "COMPLETED",
                "task": self.task,
                "license": "Apache-2.0",
                "fast": False,
                "nr_thr_resamp": self.nr_thr_resamp,
                "nr_thr_saving": self.nr_thr_saving,
                "device": device,
                "totalseg_home_dir": str(ts_home),
                "original_shape": align_meta["original_shape"],
                "aligned_shape": align_meta["aligned_shape"],
                "grid_aligned": align_meta["aligned"],
                "organs_mapped": sorted({DEFAULT_ORGAN_ID_TO_NAME[int(i)] for i in np.unique(canon) if int(i) in DEFAULT_ORGAN_ID_TO_NAME}),
            }
        except Exception as exc:
            return None, {
                "status": "FAILED_FALLBACK_MONAI",
                "task": self.task,
                "fast": False,
                "nr_thr_resamp": self.nr_thr_resamp,
                "nr_thr_saving": self.nr_thr_saving,
                "totalseg_home_dir": str(ts_home),
                "reason": f"{type(exc).__name__}: {exc}",
            }
        finally:
            del out_img, nib_img, arr
            self.unload()

    def unload(self) -> None:
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except Exception:
            pass


def segment_breasts_subtask(
    input_nifti_path: str | Path,
    output_path: str | Path,
    target_shape: Optional[Tuple[int, int, int]] = None,
    existing_canonical_atlas: Optional[Any] = None,
    weights_dir: Optional[str | Path] = None,
) -> Tuple[Optional[Any], Dict[str, Any]]:
    """
    Run TotalSegmentator `task='breasts'` sequentially, mapping left/right breast parenchyma
    (`breast_left -> 19`, `breast_right -> 20`) into the canonical atlas. Never crashes when
    package or weights are missing — emits an explicit `UnableToAssessFlag`.
    """
    validate_totalsegmentator_task("breasts")
    adapter = TotalSegmentatorAdapter(task="breasts", fast=False, weights_dir=weights_dir)
    ts_home = adapter._resolve_totalseg_home()
    if not adapter.is_installed():
        flag = UnableToAssessFlag(
            region="thorax_breast_axilla",
            reason_code="MODEL_WEIGHTS_UNAVAILABLE",
            detail="TotalSegmentator package is not installed; breast parenchyma was not segmented.",
            affected_findings=("breast mass", "chest wall involvement"),
            mitigation_note="Install TotalSegmentator and download `breasts` weights, or review source CT manually.",
        )
        return existing_canonical_atlas, {
            "status": "SKIPPED_NOT_INSTALLED",
            "task": "breasts",
            "totalseg_home_dir": str(ts_home),
            "organs_mapped": [],
            "unable_to_assess": flag.to_dict(),
        }

    out_p = Path(output_path).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    raw_out = None
    try:
        import nibabel as nib
        import numpy as np
        import torch

        device = "gpu" if torch.cuda.is_available() else "cpu"
        from totalsegmentator.python_api import totalsegmentator

        raw_out = totalsegmentator(
            input=str(input_nifti_path),
            output=str(out_p),
            task="breasts",
            fast=False,
            device=device,
            quiet=True,
            nr_thr_resamp=1,
            nr_thr_saving=1,
        )
        breast_canon = None
        if out_p.is_dir():
            for fname, cid in (("breast_left.nii.gz", 19), ("breast_right.nii.gz", 20), ("left_breast.nii.gz", 19), ("right_breast.nii.gz", 20)):
                fpath = out_p / fname
                if fpath.is_file():
                    m_arr = np.asarray(nib.load(str(fpath)).dataobj) > 0
                    if breast_canon is None:
                        breast_canon = np.zeros(m_arr.shape, dtype=np.int32)
                    breast_canon[m_arr] = cid
        elif hasattr(raw_out, "dataobj") or out_p.is_file():
            arr = np.asarray(raw_out.dataobj if hasattr(raw_out, "dataobj") else nib.load(str(out_p)).dataobj, dtype=np.int32)
            breast_canon = np.zeros_like(arr, dtype=np.int32)
            # In standard multi-label breast output: 1 -> left/right, 2 -> contralateral
            breast_canon[arr == 1] = 19
            breast_canon[arr == 2] = 20

        if breast_canon is None:
            flag = UnableToAssessFlag(
                region="thorax_breast_axilla",
                reason_code="UNSEGMENTED_ANATOMY",
                detail="TotalSegmentator `breasts` ran but returned no breast masks.",
            )
            return existing_canonical_atlas, {
                "status": "EMPTY_OUTPUT",
                "task": "breasts",
                "organs_mapped": [],
                "unable_to_assess": flag.to_dict(),
            }

        if target_shape is not None and tuple(int(s) for s in breast_canon.shape) != tuple(int(s) for s in target_shape):
            breast_canon, _ = align_label_map_nearest_neighbor(breast_canon, target_shape)

        merged = breast_canon
        if existing_canonical_atlas is not None:
            base = np.asarray(existing_canonical_atlas, dtype=np.int32).copy()
            if base.shape == breast_canon.shape:
                fill_mask = (base == 0) & (breast_canon > 0)
                base[fill_mask] = breast_canon[fill_mask]
                merged = base

        mapped_names = sorted({DEFAULT_ORGAN_ID_TO_NAME[int(i)] for i in np.unique(breast_canon) if int(i) in (19, 20)})
        return merged, {
            "status": "COMPLETED",
            "task": "breasts",
            "device": device,
            "totalseg_home_dir": str(ts_home),
            "organs_mapped": mapped_names,
            "unable_to_assess": None,
        }
    except Exception as exc:
        flag = UnableToAssessFlag(
            region="thorax_breast_axilla",
            reason_code="MODEL_WEIGHTS_UNAVAILABLE",
            detail=f"TotalSegmentator `breasts` failed ({type(exc).__name__}: {exc}).",
            affected_findings=("breast mass", "chest wall involvement"),
        )
        return existing_canonical_atlas, {
            "status": "FAILED_UNABLE_TO_ASSESS",
            "task": "breasts",
            "totalseg_home_dir": str(ts_home),
            "organs_mapped": [],
            "reason": f"{type(exc).__name__}: {exc}",
            "unable_to_assess": flag.to_dict(),
        }
    finally:
        del raw_out
        adapter.unload()
