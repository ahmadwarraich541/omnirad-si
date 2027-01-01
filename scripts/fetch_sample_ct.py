"""
Fetch a Real Open-Access 3D Abdominal/Liver CT Scan + Ground-Truth Mask & Baseline Metrics.

What this script does:
  1. Downloads 1–2 real 3D abdominal CT scans (`.nii.gz`) + expert ground-truth
     liver/tumor masks from the open-access **Medical Segmentation Decathlon
     `Task03_Liver`** dataset into the configured datasets directory:
       - Locally: `E:\\antigravity\\radiology-ai-workflow\\data\\Task03_Liver_sample`
       - Colab:   `/content/drive/MyDrive/radiology_research/datasets/Task03_Liver_sample`
  2. Uses individual `.nii.gz` download from Hugging Face (`MedOtter/msd-liver`,
     derived from MSD `Task03_Liver`, CC-BY-SA 4.0) by default (~30–60 MB per case)
     so Google Drive storage stays tiny instead of pulling the full 27 GB tar archive
     (an explicit `--source monai_s3_tar` option is also included if full-archive
     extraction is ever desired).
  3. Extracts binary ground-truth NIfTI masks for:
       - Whole liver (`label > 0`, since MSD Task03 encodes 1=liver, 2=liver tumor)
       - Liver tumor (`label == 2`)
     and deterministically computes exact ground-truth physical volume (`volume_cc`,
     `volume_mm3`) and diameter (`max_diameter_mm`, `max_axial_diameter_mm`) using
     `pipeline.segment_measure.compute_mask_measurements` for direct benchmarking
     against BiomedParse v2 predictions!

Usage:
  python scripts/fetch_sample_ct.py
  python scripts/fetch_sample_ct.py --cases liver_0 liver_102
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tarfile
from pathlib import Path
from typing import Any, Dict, List, Optional


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import load_config
from pipeline.ingest_preprocess import spacing_from_affine
from pipeline.segment_measure import compute_mask_measurements, save_mask_nifti


HF_MSD_LIVER_REPO = "MedOtter/msd-liver"
MONAI_MSD_TASK03_URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task03_Liver.tar"


def _fetch_from_hf_msd_liver(case_ids: List[str], dest_dir: Path) -> List[Dict[str, Path]]:
    """
    Download only the requested single-case `.nii.gz` CT image and ground-truth label
    files from Hugging Face `MedOtter/msd-liver` (MSD Task03_Liver mirror).
    """
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "huggingface_hub is required to fetch single-case MSD Task03_Liver NIfTI files. "
            "Install it with `pip install huggingface_hub`."
        ) from exc

    images_dir = dest_dir / "imagesTr"
    labels_dir = dest_dir / "labelsTr"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    fetched: List[Dict[str, Path]] = []
    for case_id in case_ids:
        stem = case_id.replace(".nii.gz", "").replace(".nii", "").strip()
        filename = f"{stem}.nii.gz"
        img_dest = images_dir / filename
        lbl_dest = labels_dir / filename

        if not (img_dest.is_file() and img_dest.stat().st_size > 0):
            print(f"Downloading CT volume: {HF_MSD_LIVER_REPO} :: imagesTr/{filename} ...")
            cached_img = hf_hub_download(
                repo_id=HF_MSD_LIVER_REPO,
                repo_type="dataset",
                filename=f"imagesTr/{filename}",
            )
            shutil.copy2(cached_img, img_dest)
        else:
            print(f"Using cached CT volume: {img_dest}")

        if not (lbl_dest.is_file() and lbl_dest.stat().st_size > 0):
            print(f"Downloading GT mask  : {HF_MSD_LIVER_REPO} :: labelsTr/{filename} ...")
            cached_lbl = hf_hub_download(
                repo_id=HF_MSD_LIVER_REPO,
                repo_type="dataset",
                filename=f"labelsTr/{filename}",
            )
            shutil.copy2(cached_lbl, lbl_dest)
        else:
            print(f"Using cached GT mask  : {lbl_dest}")

        fetched.append({"case_id": stem, "image": img_dest, "label": lbl_dest})

    return fetched


def _fetch_from_monai_tar(case_ids: List[str], dest_dir: Path, keep_tar: bool = False) -> List[Dict[str, Path]]:
    """
    Alternative official MSD `Task03_Liver.tar` download via MONAI `download_url`,
    extracting ONLY the requested 1–2 cases and optionally removing the large tar file.
    """
    try:
        from monai.apps import download_url
    except ImportError as exc:
        raise ImportError("MONAI is required for `--source monai_s3_tar`.") from exc

    tar_path = dest_dir / "Task03_Liver.tar"
    download_url(url=MONAI_MSD_TASK03_URL, filepath=str(tar_path))

    images_dir = dest_dir / "imagesTr"
    labels_dir = dest_dir / "labelsTr"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    wanted_stems = {c.replace(".nii.gz", "").replace(".nii", "").strip() for c in case_ids}
    fetched_map: Dict[str, Dict[str, Path]] = {s: {"case_id": s} for s in wanted_stems}  # type: ignore[misc]

    with tarfile.open(tar_path, "r") as tar:
        for member in tar.getmembers():
            for stem in wanted_stems:
                if member.name.endswith(f"imagesTr/{stem}.nii.gz"):
                    out_p = images_dir / f"{stem}.nii.gz"
                    with tar.extractfile(member) as src, open(out_p, "wb") as dst:  # type: ignore[union-attr]
                        shutil.copyfileobj(src, dst)
                    fetched_map[stem]["image"] = out_p
                elif member.name.endswith(f"labelsTr/{stem}.nii.gz"):
                    out_p = labels_dir / f"{stem}.nii.gz"
                    with tar.extractfile(member) as src, open(out_p, "wb") as dst:  # type: ignore[union-attr]
                        shutil.copyfileobj(src, dst)
                    fetched_map[stem]["label"] = out_p

    if not keep_tar and tar_path.is_file():
        tar_path.unlink()

    results: List[Dict[str, Path]] = []
    for stem in wanted_stems:
        entry = fetched_map[stem]
        if "image" not in entry or "label" not in entry:
            raise FileNotFoundError(f"Case '{stem}' was not found inside {MONAI_MSD_TASK03_URL}.")
        results.append(entry)
    return results


def compute_ground_truth_baseline(case_entry: Dict[str, Path], dest_dir: Path) -> Dict[str, Any]:
    """
    Load the real NIfTI CT + MSD Task03 reference label in canonical RAS orientation,
    export binary ground-truth masks (`liver` = label > 0, `liver_tumor` = label == 2),
    and compute exact reference physical volume (cc/mm^3) and max diameters (mm).
    """
    try:
        import nibabel as nib
        import numpy as np
        from monai.transforms import Compose, EnsureChannelFirst, LoadImage, Orientation
    except ImportError as exc:
        raise ImportError(
            f"MONAI, nibabel, and numpy are required to compute ground-truth metrics ({exc})."
        ) from exc

    case_id = str(case_entry["case_id"])
    img_path = case_entry["image"]
    lbl_path = case_entry["label"]

    # Reorient label to RAS using nearest-neighbor interpolation so axes match ingest_preprocess.py
    lbl_pipeline = Compose(
        [
            LoadImage(reader="NibabelReader", image_only=True, ensure_channel_first=False),
            EnsureChannelFirst(channel_dim="no_channel"),
            Orientation(axcodes="RAS"),
        ]
    )
    lbl_tensor = lbl_pipeline(str(lbl_path))
    affine = np.asarray(lbl_tensor.affine, dtype=np.float64)
    spacing_mm = spacing_from_affine(affine)
    lbl_arr = np.rint(np.asarray(lbl_tensor)[0]).astype(np.int16)

    # Verify CT volume shape matches ground-truth label shape
    ct_img = nib.load(str(img_path))
    if ct_img.shape[:3] != nib.load(str(lbl_path)).shape[:3]:
        raise ValueError(
            f"CT shape {ct_img.shape} and GT mask shape {nib.load(str(lbl_path)).shape} mismatch for {case_id}."
        )

    gt_masks_dir = dest_dir / "ground_truth_masks"
    gt_masks_dir.mkdir(parents=True, exist_ok=True)

    # MSD Task03_Liver encoding: 0 = background, 1 = liver, 2 = liver tumor
    whole_liver_mask = (lbl_arr > 0).astype(np.uint8)
    liver_tumor_mask = (lbl_arr == 2).astype(np.uint8)

    liver_gt_path = save_mask_nifti(
        whole_liver_mask, affine, gt_masks_dir / f"{case_id}_gt_liver_mask.nii.gz"
    )
    tumor_gt_path = save_mask_nifti(
        liver_tumor_mask, affine, gt_masks_dir / f"{case_id}_gt_liver_tumor_mask.nii.gz"
    )

    liver_metrics = compute_mask_measurements(
        binary_mask=whole_liver_mask,
        spacing_mm=spacing_mm,
        prompt="liver",
        mask_nifti_path=str(liver_gt_path),
    )
    tumor_metrics = compute_mask_measurements(
        binary_mask=liver_tumor_mask,
        spacing_mm=spacing_mm,
        prompt="liver tumor",
        mask_nifti_path=str(tumor_gt_path),
    )

    summary = {
        "case_id": case_id,
        "dataset": "Medical Segmentation Decathlon - Task03_Liver (CC-BY-SA 4.0)",
        "ct_nifti_path": str(img_path.resolve()),
        "raw_multiclass_label_path": str(lbl_path.resolve()),
        "ras_shape": list(whole_liver_mask.shape),
        "spacing_mm": list(spacing_mm),
        "ground_truth": {
            "liver": liver_metrics.to_dict(),
            "liver_tumor": tumor_metrics.to_dict(),
        },
    }
    metrics_json_path = dest_dir / f"{case_id}_ground_truth_metrics.json"
    metrics_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fetch 1-2 real open-access 3D liver CT scans + ground-truth masks and compute baseline metrics."
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        default=["liver_0"],
        help="Case ID(s) from MSD Task03_Liver to download (default: liver_0).",
    )
    parser.add_argument(
        "--source",
        choices=["hf_msd_liver", "monai_s3_tar"],
        default="hf_msd_liver",
        help="Download single-case NIfTI via Hugging Face (fast, ~35 MB) or full MSD tar via MONAI.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional override directory (defaults to config.data.datasets_dir / 'Task03_Liver_sample').",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    cfg = load_config(apply_env=True)

    dest_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else (cfg.data.datasets_dir / "Task03_Liver_sample").resolve()
    )
    dest_dir.mkdir(parents=True, exist_ok=True)

    try:
        if args.source == "hf_msd_liver":
            cases = _fetch_from_hf_msd_liver(args.cases, dest_dir)
        else:
            cases = _fetch_from_monai_tar(args.cases, dest_dir)

        manifest: List[Dict[str, Any]] = []
        for entry in cases:
            baseline = compute_ground_truth_baseline(entry, dest_dir)
            manifest.append(baseline)
    except Exception as exc:
        print(f"[ERROR] Sample CT fetch failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    manifest_path = dest_dir / "sample_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print(f"Saved sample CT dataset & ground-truth baseline to: {dest_dir}")
    print(f"Manifest file: {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
