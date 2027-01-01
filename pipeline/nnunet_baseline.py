"""
Model 2 Segmentation Baseline: `nnU-Net v2` Predictor with Pretrained MONAI Bundle Fallback.

Execution hierarchy (zero dummy masks or fake probabilities):
  1. **Trained `nnU-Net v2` Checkpoint (`nnUNet_results`)**:
     Scans `cfg.nnunet.nnUNet_results` (or an explicit model folder) for a trained
     `nnUNetTrainer__*` checkpoint whose `dataset.json` labels match the requested
     target `prompt`. Runs `nnUNetPredictor.predict_single_npy_array(...,
     save_or_return_probabilities=True)` to extract BOTH the 3D mask and the exact
     foreground softmax probability (`mean_probability_pct`), saving `mask_nnunet.nii.gz`.
  2. **Pretrained MONAI Model Zoo Bundle (`wholeBody_ct_segmentation`)**:
     If no trained `nnUNet_results` checkpoint is present yet, automatically falls back
     to MONAI's pretrained 104-structure 3D SegResNet CT bundle (`wholeBody_ct_segmentation`),
     running sliding-window GPU inference and computing exact foreground softmax
     `mean_probability_pct` for matching anatomical structures (e.g., liver, spleen,
     kidneys, pancreas, gallbladder, stomach, lungs, aorta).
  3. **Transparent `MODEL_2_NOT_TRAINED` Status**:
     If `nnUNet_results` has no trained model AND the requested prompt is a lesion class
     outside the pretrained MONAI organ ontology (e.g., `"liver tumor"` before training a
     tumor nnU-Net) or the bundle cannot be downloaded offline, returns
     `status="MODEL_2_NOT_TRAINED"` with the exact reason so downstream consensus &
     audit logs record it honestly without crashing or faking a mask.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config import ProjectConfig, load_config
from pipeline.ingest_preprocess import (
    CT_WINDOW_PRESETS,
    PreprocessedStudy,
    load_and_preprocess_ct,
)
from pipeline.segment_measure import (
    SegmentationMeasurement,
    compute_mask_measurements,
    save_mask_nifti,
)


# Pretrained MONAI `wholeBody_ct_segmentation` v0.2.7 (TotalSegmentator 104-class) prompt mapping.
# Verified directly against configs/metadata.json channel_def.
MONAI_WHOLEBODY_PROMPT_TO_LABELS: Dict[str, List[int]] = {
    "spleen": [1],
    "kidney_right": [2],
    "right kidney": [2],
    "kidney_left": [3],
    "left kidney": [3],
    "kidney": [2, 3],
    "kidneys": [2, 3],
    "gallbladder": [4],
    "liver": [5],
    "hepatic": [5],
    "stomach": [6],
    "aorta": [7],
    "inferior_vena_cava": [8],
    "inferior vena cava": [8],
    "ivc": [8],
    "portal_vein_and_splenic_vein": [9],
    "portal vein": [9],
    "pancreas": [10],
    "adrenal_gland_right": [11],
    "right adrenal gland": [11],
    "right adrenal": [11],
    "adrenal_gland_left": [12],
    "left adrenal gland": [12],
    "left adrenal": [12],
    "adrenal": [11, 12],
    "adrenal gland": [11, 12],
    "adrenal glands": [11, 12],
    "lung_upper_lobe_left": [13],
    "lung_lower_lobe_left": [14],
    "lung_left": [13, 14],
    "left lung": [13, 14],
    "lung_upper_lobe_right": [15],
    "lung_middle_lobe_right": [16],
    "lung_lower_lobe_right": [17],
    "lung_right": [15, 16, 17],
    "right lung": [15, 16, 17],
    "lung": [13, 14, 15, 16, 17],
    "lungs": [13, 14, 15, 16, 17],
    "vertebrae": list(range(18, 42)),
    "spine": list(range(18, 42)),
    "lumbar_spine": [18, 19, 20, 21, 22],
    "lumbar spine": [18, 19, 20, 21, 22],
    "thoracic_spine": list(range(23, 35)),
    "thoracic spine": list(range(23, 35)),
    "cervical_spine": list(range(35, 42)),
    "cervical spine": list(range(35, 42)),
    "esophagus": [42],
    "oesophagus": [42],
    "trachea": [43],
    "heart_myocardium": [44],
    "heart_atrium_left": [45],
    "heart_ventricle_left": [46],
    "heart_atrium_right": [47],
    "heart_ventricle_right": [48],
    "heart": [44, 45, 46, 47, 48],
    "pulmonary_artery": [49],
    "pulmonary artery": [49],
    "brain": [50],
    "small_bowel": [55],
    "small bowel": [55],
    "duodenum": [56],
    "colon": [57],
    "sacrum": [92],
    "urinary_bladder": [104],
    "urinary bladder": [104],
    "bladder": [104],
}

CANONICAL_ORGAN_PANEL_SPEC: Tuple[Tuple[int, str, Tuple[int, ...]], ...] = (
    (1, "liver", (5,)),
    (2, "spleen", (1,)),
    (3, "kidney_right", (2,)),
    (4, "kidney_left", (3,)),
    (5, "pancreas", (10,)),
    (6, "gallbladder", (4,)),
    (7, "stomach", (6,)),
    (8, "aorta", (7,)),
    (9, "inferior_vena_cava", (8,)),
    (10, "portal_vein_and_splenic_vein", (9,)),
    (11, "lung_right", (15, 16, 17)),
    (12, "lung_left", (13, 14)),
    (13, "heart", (44, 45, 46, 47, 48)),
    (14, "esophagus", (42,)),
    (15, "colon", (57,)),
    (16, "urinary_bladder", (104,)),
    (17, "spine", tuple(range(18, 42))),
    (18, "sacrum", (92,)),
)
CANONICAL_ORGAN_ID_TO_NAME: Dict[int, str] = {
    oid: name for oid, name, _ in CANONICAL_ORGAN_PANEL_SPEC
}


def resolve_monai_wholebody_labels(prompt: str) -> Optional[List[int]]:
    """
    Resolve an anatomical CT prompt (handling underscores, hyphens, and case)
    to MONAI `wholeBody_ct_segmentation` class indices, returning None for
    lesion/tumor prompts not present in the anatomical organ ontology.
    """
    raw_lower = prompt.strip().lower()
    spaced = raw_lower.replace("_", " ").replace("-", " ")
    spaced = " ".join(spaced.split())
    underscored = spaced.replace(" ", "_")

    for candidate in (raw_lower, spaced, underscored):
        if candidate in MONAI_WHOLEBODY_PROMPT_TO_LABELS:
            return list(MONAI_WHOLEBODY_PROMPT_TO_LABELS[candidate])
    return None


@dataclass(frozen=True)
class Model2BaselineResult:
    """Standardized output from Model 2 (`nnU-Net v2` or Pretrained MONAI Bundle)."""

    status: str  # "COMPLETED_NNUNET_V2", "COMPLETED_MONAI_BUNDLE", or "MODEL_2_NOT_TRAINED"
    model_name: str
    prompt: str
    status_reason: str
    measurement: Optional[SegmentationMeasurement]
    mask_nifti_path: Optional[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _match_nnunet_label_indices(labels_dict: Dict[str, Any], prompt: str) -> List[int]:
    """
    Match `prompt` against an `nnU-Net v2` `dataset.json["labels"]` dictionary.
    Special case: in MSD `Task03_Liver` (`{"background": 0, "liver": 1, "cancer": 2}`),
    whole `"liver"` corresponds to `[1, 2]` while `"liver tumor"` / `"cancer"` maps to `[2]`.
    """
    norm_prompt = prompt.strip().lower()
    normalized_map: Dict[str, int] = {}
    for k, v in labels_dict.items():
        if isinstance(v, int) and v > 0:
            normalized_map[str(k).strip().lower()] = int(v)

    if norm_prompt == "liver" and "liver" in normalized_map:
        matched = [normalized_map["liver"]]
        for tumor_alias in ("cancer", "tumor", "liver tumor", "hepatic tumor"):
            if tumor_alias in normalized_map and normalized_map[tumor_alias] not in matched:
                matched.append(normalized_map[tumor_alias])
        return sorted(matched)

    if norm_prompt in ("liver tumor", "hepatic tumor", "tumor", "cancer"):
        for alias in (norm_prompt, "cancer", "tumor", "liver_tumor"):
            if alias in normalized_map:
                return [normalized_map[alias]]

    if norm_prompt in normalized_map:
        return [normalized_map[norm_prompt]]

    return [idx for name, idx in normalized_map.items() if norm_prompt in name or name in norm_prompt]


def find_trained_nnunet_folder(
    nnunet_results_dir: Path,
    prompt: str,
) -> Optional[Tuple[Path, List[int], List[str]]]:
    """
    Search `nnUNet_results` for a trained model folder (`nnUNetTrainer__*`) with valid
    `dataset.json`, `plans.json`, and at least one trained fold checkpoint matching `prompt`.
    """
    if not nnunet_results_dir.is_dir():
        return None

    for dataset_json_path in sorted(nnunet_results_dir.rglob("dataset.json")):
        trainer_dir = dataset_json_path.parent
        plans_path = trainer_dir / "plans.json"
        if not plans_path.is_file():
            continue

        folds_found: List[str] = []
        for fold_dir in sorted(trainer_dir.glob("fold_*")):
            if (fold_dir / "checkpoint_final.pth").is_file() or (fold_dir / "checkpoint_best.pth").is_file():
                fold_suffix = fold_dir.name.replace("fold_", "")
                folds_found.append(fold_suffix)

        if not folds_found:
            continue

        try:
            ds_meta = json.loads(dataset_json_path.read_text(encoding="utf-8"))
        except Exception:
            continue

        labels = ds_meta.get("labels", {})
        if not isinstance(labels, dict):
            continue

        matched_indices = _match_nnunet_label_indices(labels, prompt)
        if matched_indices:
            return trainer_dir, matched_indices, folds_found

    return None


class NNUNetOrMonaiSegmenter:
    """
    VRAM-safe Model 2 wrapper executing trained `nnU-Net v2` when available in
    `nnUNet_results`, or falling back cleanly to MONAI's pretrained SegResNet bundle.
    """

    def __init__(
        self,
        config: Optional[ProjectConfig] = None,
        nnunet_model_dir: Optional[str | Path] = None,
        enable_monai_bundle_fallback: bool = True,
    ) -> None:
        self.cfg = config or load_config(apply_env=True)
        self.explicit_nnunet_dir = (
            Path(nnunet_model_dir).expanduser().resolve() if nnunet_model_dir else None
        )
        self.enable_monai_bundle_fallback = enable_monai_bundle_fallback
        self._active_model_obj: Any = None
        self._last_organ_label_map_xyz: Optional[Any] = None

    def get_last_organ_label_map(self) -> Tuple[Optional[Any], Dict[int, str]]:
        """Return `(uint8 RAS multi-organ label map, canonical ID->name map)` from the last MONAI run."""
        return self._last_organ_label_map_xyz, dict(CANONICAL_ORGAN_ID_TO_NAME)

    def clear_cached_organ_map(self) -> None:
        """Release the cached 3D organ label map from CPU RAM once downstream biomarkers finish."""
        self._last_organ_label_map_xyz = None

    def unload_model(self) -> None:
        """Explicitly release nnU-Net v2 or MONAI SegResNet weights from GPU VRAM."""
        if self._active_model_obj is not None:
            del self._active_model_obj
            self._active_model_obj = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def _run_trained_nnunet(
        self,
        study: PreprocessedStudy,
        trainer_dir: Path,
        label_indices: List[int],
        folds: List[str],
        prompt: str,
        output_mask_path: Optional[Path],
    ) -> Tuple[Optional[Any], Model2BaselineResult]:
        """Run real `nnUNetPredictor` inference and reorient mask + softmax probs to RAS."""
        import numpy as np
        import SimpleITK as sitk
        import torch
        from monai.transforms import Compose, EnsureChannelFirst, LoadImage, Orientation
        from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required for nnU-Net v2 3D inference.")

        scan_path = Path(study.metadata.input_path)
        if not scan_path.is_file():
            raise FileNotFoundError(
                f"nnU-Net v2 SimpleITKIO requires a NIfTI scan file; got '{scan_path}'."
            )

        predictor = nnUNetPredictor(
            tile_step_size=0.5,
            use_gaussian=True,
            use_mirroring=False,
            perform_everything_on_device=True,
            device=torch.device("cuda", 0),
            verbose=False,
            allow_tqdm=False,
        )
        self._active_model_obj = predictor

        parsed_folds: Any = [int(f) if f.isdigit() else f for f in folds]
        checkpoint_name = (
            "checkpoint_final.pth"
            if (trainer_dir / f"fold_{folds[0]}" / "checkpoint_final.pth").is_file()
            else "checkpoint_best.pth"
        )
        predictor.initialize_from_trained_model_folder(
            str(trainer_dir),
            use_folds=parsed_folds,
            checkpoint_name=checkpoint_name,
        )

        img_sitk, props = SimpleITKIO().read_images([str(scan_path)])
        seg_zyx, probs_czyx = predictor.predict_single_npy_array(
            input_image=img_sitk,
            image_properties=props,
            segmentation_previous_stage=None,
            output_file_truncated=None,
            save_or_return_probabilities=True,
        )

        target_mask_zyx = np.isin(seg_zyx, label_indices).astype(np.uint8)
        target_prob_zyx = np.zeros_like(probs_czyx[0], dtype=np.float32)
        for idx in label_indices:
            if 0 <= idx < probs_czyx.shape[0]:
                target_prob_zyx += np.asarray(probs_czyx[idx], dtype=np.float32)
        target_prob_zyx = np.clip(target_prob_zyx, 0.0, 1.0)

        # Write temporary NIfTIs with original SimpleITK geometry, then reorient to RAS via MONAI
        ref_itk = sitk.ReadImage(str(scan_path))
        ras_loader = Compose(
            [
                LoadImage(reader="NibabelReader", image_only=True, ensure_channel_first=False),
                EnsureChannelFirst(channel_dim="no_channel"),
                Orientation(axcodes="RAS"),
            ]
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_mask_p = Path(tmp_dir) / "nnunet_mask.nii.gz"
            tmp_prob_p = Path(tmp_dir) / "nnunet_prob.nii.gz"

            mask_itk = sitk.GetImageFromArray(target_mask_zyx)
            mask_itk.CopyInformation(ref_itk)
            sitk.WriteImage(mask_itk, str(tmp_mask_p))

            prob_itk = sitk.GetImageFromArray(target_prob_zyx)
            prob_itk.CopyInformation(ref_itk)
            sitk.WriteImage(prob_itk, str(tmp_prob_p))

            mask_xyz = (np.asarray(ras_loader(str(tmp_mask_p)))[0] > 0.5).astype(np.uint8)
            prob_xyz = np.clip(np.asarray(ras_loader(str(tmp_prob_p)), dtype=np.float32)[0], 0.0, 1.0)

        saved_path_str: Optional[str] = None
        if output_mask_path is not None:
            saved_path_str = str(save_mask_nifti(mask_xyz, study.affine, output_mask_path))

        model_label = f"nnU-Net v2 ({trainer_dir.parent.name})"
        measurement = compute_mask_measurements(
            binary_mask=mask_xyz,
            spacing_mm=study.spacing_mm,
            prompt=prompt,
            mask_nifti_path=saved_path_str,
            probability_volume=prob_xyz,
            model_name=model_label,
        )
        return mask_xyz, Model2BaselineResult(
            status="COMPLETED_NNUNET_V2",
            model_name=model_label,
            prompt=prompt,
            status_reason=f"Executed trained nnU-Net v2 checkpoint from {trainer_dir}.",
            measurement=measurement,
            mask_nifti_path=saved_path_str,
        )

    def _run_monai_pretrained_bundle(
        self,
        study: PreprocessedStudy,
        prompt: str,
        target_indices: List[int],
        output_mask_path: Optional[Path],
    ) -> Tuple[Optional[Any], Model2BaselineResult]:
        """
        Fallback when `nnUNet_results` is empty: run MONAI's pretrained
        `wholeBody_ct_segmentation` SegResNet 3D bundle on GPU and extract real
        softmax foreground probabilities resampled to `study.volume_normalized.shape`.
        """
        import numpy as np
        import torch
        import torch.nn.functional as F
        from monai.bundle import ConfigParser, download
        from monai.inferers import SlidingWindowInferer
        from monai.transforms import (
            Compose,
            EnsureChannelFirst,
            LoadImage,
            Orientation,
            ScaleIntensityRanged,
            Spacing,
        )

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required for MONAI wholeBody_ct_segmentation 3D inference.")

        bundles_root = (self.cfg.weights.weights_root / "monai_bundles").resolve()
        bundles_root.mkdir(parents=True, exist_ok=True)
        bundle_dir = bundles_root / "wholeBody_ct_segmentation"
        model_pt = bundle_dir / "models" / "model.pt"
        inf_cfg_path = bundle_dir / "configs" / "inference.json"
        meta_json_path = bundle_dir / "configs" / "metadata.json"

        if not (model_pt.is_file() and inf_cfg_path.is_file()):
            download(
                name="wholeBody_ct_segmentation",
                bundle_dir=str(bundles_root),
                progress=True,
            )

        # Verify label indices directly against bundle metadata.json if available
        resolved_indices = list(target_indices)
        if meta_json_path.is_file():
            try:
                meta_obj = json.loads(meta_json_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError, ValueError):
                meta_obj = {}
            channel_def = (
                meta_obj.get("network_data_format", {})
                .get("outputs", {})
                .get("pred", {})
                .get("channel_def", {})
            )
            if isinstance(channel_def, dict) and channel_def:
                norm_p = prompt.strip().lower()
                dynamic_matches = [
                    int(idx_str)
                    for idx_str, cname in channel_def.items()
                    if str(idx_str).isdigit()
                    and int(idx_str) > 0
                    and (norm_p == str(cname).lower().replace("_", " ") or norm_p in str(cname).lower().replace("_", " "))
                ]
                if dynamic_matches:
                    resolved_indices = sorted(set(dynamic_matches))

        parser = ConfigParser()
        parser.read_config(str(inf_cfg_path))
        network = parser.get_parsed_content("network_def")
        state_dict = torch.load(str(model_pt), map_location="cuda")
        network.load_state_dict(state_dict)
        network = network.to("cuda").eval()
        self._active_model_obj = network

        # Preprocess raw CT scan strictly to wholeBody_ct_segmentation's training space (1.5mm RAS, [-1024, 1024] -> [0, 1])
        prep_spatial = Compose(
            [
                LoadImage(
                    reader="PydicomReader" if study.metadata.input_format == "dicom_series" else "NibabelReader",
                    image_only=True,
                    ensure_channel_first=False,
                ),
                EnsureChannelFirst(channel_dim="no_channel"),
                Orientation(axcodes="RAS"),
                Spacing(pixdim=(1.5, 1.5, 1.5), mode="bilinear"),
            ]
        )
        resampled_t = prep_spatial(study.metadata.input_path)
        scaled_t = ScaleIntensityRanged(
            keys=["image"],
            a_min=-1024.0,
            a_max=1024.0,
            b_min=0.0,
            b_max=1.0,
            clip=True,
        )({"image": resampled_t})["image"]

        inp_5d = torch.as_tensor(scaled_t, dtype=torch.float32).unsqueeze(0).to("cuda")

        # Memory-safe wrapper: extracts target foreground + 16 canonical organs as float16
        # inside each sliding window so CPU stitching handles all organs in ONE pass (~600 MB RAM).
        idx_tensor = torch.tensor(resolved_indices, device="cuda", dtype=torch.long)
        panel_idx_tensors = [
            torch.tensor(raw_ids, device="cuda", dtype=torch.long)
            for _, _, raw_ids in CANONICAL_ORGAN_PANEL_SPEC
        ]

        def _window_target_prob_fn(patch_x: Any) -> Any:
            logits = network(patch_x)
            probs = torch.softmax(logits.float(), dim=1)
            chans = [torch.index_select(probs, dim=1, index=idx_tensor).sum(dim=1, keepdim=True)]
            for o_idx in panel_idx_tensors:
                chans.append(torch.index_select(probs, dim=1, index=o_idx).sum(dim=1, keepdim=True))
            return torch.cat(chans, dim=1).half()

        inferer = SlidingWindowInferer(
            roi_size=(96, 96, 96),
            sw_batch_size=2,
            overlap=0.5,
            mode="gaussian",
            sw_device="cuda",
            device="cpu",
        )

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            stitched_15mm = inferer(inp_5d, _window_target_prob_fn)

        fg_prob_15mm = stitched_15mm[:, 0:1].float()
        organ_probs_15mm = stitched_15mm[:, 1:].float()
        max_org_prob, max_org_idx = organ_probs_15mm.max(dim=1)
        org_labels_15mm = torch.where(
            max_org_prob >= 0.5,
            max_org_idx + 1,
            torch.zeros_like(max_org_idx),
        ).unsqueeze(1).float()

        # Interpolate probability map & canonical multi-organ label map back to native RAS shape
        target_shape = tuple(int(s) for s in study.volume_normalized.shape)
        fg_prob_native = F.interpolate(
            fg_prob_15mm,
            size=target_shape,
            mode="trilinear",
            align_corners=False,
        )[0, 0].cpu().numpy()

        org_labels_native = F.interpolate(
            org_labels_15mm,
            size=target_shape,
            mode="nearest",
        )[0, 0].to(torch.uint8).cpu().numpy()
        self._last_organ_label_map_xyz = org_labels_native

        del stitched_15mm, fg_prob_15mm, organ_probs_15mm, max_org_prob, max_org_idx, org_labels_15mm
        gc.collect()

        fg_prob_native = np.clip(fg_prob_native, 0.0, 1.0)
        binary_mask_xyz = (fg_prob_native >= 0.5).astype(np.uint8)

        saved_path_str: Optional[str] = None
        if output_mask_path is not None:
            saved_path_str = str(save_mask_nifti(binary_mask_xyz, study.affine, output_mask_path))

        model_label = "MONAI SegResNet (wholeBody_ct_segmentation)"
        measurement = compute_mask_measurements(
            binary_mask=binary_mask_xyz,
            spacing_mm=study.spacing_mm,
            prompt=prompt,
            mask_nifti_path=saved_path_str,
            probability_volume=fg_prob_native,
            model_name=model_label,
        )
        return binary_mask_xyz, Model2BaselineResult(
            status="COMPLETED_MONAI_BUNDLE",
            model_name=model_label,
            prompt=prompt,
            status_reason=(
                "No trained nnU-Net v2 checkpoint found in nnUNet_results; executed "
                f"pretrained MONAI bundle `wholeBody_ct_segmentation` (labels={resolved_indices})."
            ),
            measurement=measurement,
            mask_nifti_path=saved_path_str,
        )

    def segment_volume(
        self,
        study: PreprocessedStudy,
        prompt: str,
        output_mask_path: Optional[str | Path] = None,
    ) -> Tuple[Optional[Any], Model2BaselineResult]:
        """
        Run Model 2 (`nnU-Net v2` if trained, else pretrained MONAI bundle, else
        `MODEL_2_NOT_TRAINED` report) and return `(binary_mask_or_none, Model2BaselineResult)`.
        """
        prompt_clean = prompt.strip()
        out_path = Path(output_mask_path).expanduser().resolve() if output_mask_path else None

        # 1. Check explicit or discovered trained nnU-Net v2 folder first
        search_root = self.explicit_nnunet_dir or self.cfg.nnunet.nnUNet_results
        trained_match = find_trained_nnunet_folder(search_root, prompt_clean)
        if trained_match is not None:
            trainer_dir, label_indices, folds = trained_match
            return self._run_trained_nnunet(
                study=study,
                trainer_dir=trainer_dir,
                label_indices=label_indices,
                folds=folds,
                prompt=prompt_clean,
                output_mask_path=out_path,
            )

        # 2. Fallback to pretrained MONAI wholeBody_ct_segmentation bundle if prompt is supported
        if self.enable_monai_bundle_fallback:
            monai_labels = resolve_monai_wholebody_labels(prompt_clean)
            if monai_labels is not None:
                try:
                    return self._run_monai_pretrained_bundle(
                        study=study,
                        prompt=prompt_clean,
                        target_indices=monai_labels,
                        output_mask_path=out_path,
                    )
                except Exception as exc:
                    return None, Model2BaselineResult(
                        status="MODEL_2_NOT_TRAINED",
                        model_name="nnU-Net v2 / MONAI Bundle",
                        prompt=prompt_clean,
                        status_reason=(
                            f"nnUNet_results has no trained checkpoint at '{search_root}', and "
                            f"MONAI pretrained bundle fallback could not run ({type(exc).__name__}: {exc})."
                        ),
                        measurement=None,
                        mask_nifti_path=None,
                    )

        # 3. Clean, honest MODEL_2_NOT_TRAINED status (never fake a mask)
        return None, Model2BaselineResult(
            status="MODEL_2_NOT_TRAINED",
            model_name="nnU-Net v2",
            prompt=prompt_clean,
            status_reason=(
                f"No trained nnU-Net v2 checkpoint matching '{prompt_clean}' was found in "
                f"'{search_root}', and '{prompt_clean}' is not in the pretrained MONAI organ bundle ontology."
            ),
            measurement=None,
            mask_nifti_path=None,
        )


# -----------------------------------------------------------------------------
# Command-Line Interface
# -----------------------------------------------------------------------------

def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Model 2 (nnU-Net v2 or MONAI pretrained bundle fallback) on a 3D CT scan."
    )
    parser.add_argument("--input", required=True, help="Path to 3D CT scan (.nii/.nii.gz or DICOM dir).")
    parser.add_argument("--prompt", default="liver", help='Target structure prompt (default: "liver").')
    parser.add_argument("--window", default="soft_tissue", choices=sorted(CT_WINDOW_PRESETS.keys()))
    parser.add_argument("--output-dir", required=True, help="Directory to write `mask_nnunet.nii.gz` and JSON.")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    mask_path = out_dir / "mask_nnunet.nii.gz"
    json_path = out_dir / "measurements_nnunet.json"

    runner = NNUNetOrMonaiSegmenter()
    try:
        study = load_and_preprocess_ct(input_path=args.input, window_preset=args.window)
        _, result = runner.segment_volume(study=study, prompt=args.prompt, output_mask_path=mask_path)
    except Exception as exc:
        print(f"[ERROR] Model 2 baseline failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        runner.unload_model()

    json_path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    print(json.dumps(result.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
