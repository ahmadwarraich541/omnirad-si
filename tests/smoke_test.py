"""
Smoke Test: Environment, GPU, Configuration, and Module Import Check.

What this script verifies (using real runtime checks only — no dummy outputs):
  1. Python runtime version (>= 3.10 recommended for MONAI 1.6.1 / nnU-Net v2)
  2. Project `config` module loading and nnU-Net v2 environment variables
  3. PyTorch installation and CUDA GPU availability (device name, VRAM, bf16)
  4. Required medical imaging & ML library imports and exact installed versions
  5. Project folder layout, v3.1 clinical governance modules, and weight directories

Usage:
  python tests/smoke_test.py
  python tests/smoke_test.py --create-dirs   # Also create configured data/weights folders
"""

from __future__ import annotations

import argparse
import importlib
import os
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple


# Ensure the project root is on sys.path when running `python tests/smoke_test.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@dataclass
class CheckResult:
    """Stores the exact outcome of a single diagnostic check."""

    name: str
    status: str  # "PASS", "WARN", or "FAIL"
    detail: str


def check_python_environment() -> CheckResult:
    """Verify Python version and print platform context."""
    major, minor, micro = sys.version_info[:3]
    version_str = f"{major}.{minor}.{micro}"
    os_info = f"{platform.system()} {platform.release()} ({platform.machine()})"

    if (major, minor) < (3, 10):
        return CheckResult(
            name="Python Runtime",
            status="FAIL",
            detail=(
                f"Python {version_str} detected on {os_info}. "
                "Python 3.10+ is required for MONAI v1.6.1, nnU-Net v2, and Transformers."
            ),
        )

    return CheckResult(
        name="Python Runtime",
        status="PASS",
        detail=f"Python {version_str} on {os_info} | Executable: {sys.executable}",
    )


def check_config_and_nnunet_env(create_dirs: bool = False) -> Tuple[CheckResult, List[str]]:
    """Verify `config/` loads cleanly and exports nnU-Net v2 environment variables."""
    notes: List[str] = []
    try:
        from config import load_config

        cfg = load_config(apply_env=True)
        if create_dirs:
            cfg.ensure_directories()

        required_vars = ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results")
        missing_vars = [var for var in required_vars if not os.environ.get(var)]
        if missing_vars:
            return (
                CheckResult(
                    name="Config & nnU-Net Env",
                    status="FAIL",
                    detail=f"Missing nnU-Net environment variables: {', '.join(missing_vars)}",
                ),
                notes,
            )

        notes.append(f"  Storage mode          : {cfg.storage_mode}")
        notes.append(f"  Data root             : {cfg.data.data_root} (exists={cfg.data.data_root.exists()})")
        notes.append(f"  Literature dir        : {cfg.data.literature_dir} (exists={cfg.data.literature_dir.exists()})")
        notes.append(f"  Weights root          : {cfg.weights.weights_root} (exists={cfg.weights.weights_root.exists()})")
        notes.append(f"  MedGemma model ID     : {cfg.weights.medgemma_model_id}")
        notes.append(f"  MedGemma local dir    : {cfg.weights.medgemma_local_dir} (exists={cfg.weights.medgemma_local_dir.exists()})")
        notes.append(f"  Pillar0 Head ID       : {cfg.weights.pillar0_head_model_id}")
        notes.append(f"  Pillar0 local dir     : {cfg.weights.pillar0_head_local_dir} (exists={cfg.weights.pillar0_head_local_dir.exists()})")
        notes.append(f"  VISTA-3D CT dir       : {cfg.weights.vista3d_ct_local_dir} (exists={cfg.weights.vista3d_ct_local_dir.exists()})")
        notes.append(f"  nnUNet_raw            : {os.environ['nnUNet_raw']}")
        notes.append(f"  nnUNet_preprocessed   : {os.environ['nnUNet_preprocessed']}")
        notes.append(f"  nnUNet_results        : {os.environ['nnUNet_results']}")

        return (
            CheckResult(
                name="Config & nnU-Net Env",
                status="PASS",
                detail="config.load_config() succeeded and nnU-Net v2 env vars are set.",
            ),
            notes,
        )
    except Exception as exc:
        return (
            CheckResult(
                name="Config & nnU-Net Env",
                status="FAIL",
                detail=f"{type(exc).__name__}: {exc}",
            ),
            notes,
        )


def check_pytorch_and_gpu() -> Tuple[CheckResult, List[str]]:
    """Verify PyTorch import and real CUDA GPU availability."""
    notes: List[str] = []
    try:
        import torch
    except Exception as exc:
        return (
            CheckResult(
                name="PyTorch & GPU",
                status="FAIL",
                detail=f"Failed to import torch -> {type(exc).__name__}: {exc}",
            ),
            notes,
        )

    torch_ver = getattr(torch, "__version__", "unknown")
    cuda_ver = getattr(torch.version, "cuda", None)
    cuda_available = torch.cuda.is_available()

    notes.append(f"  PyTorch version    : {torch_ver}")
    notes.append(f"  CUDA build version : {cuda_ver or 'None (CPU-only PyTorch build)'}")
    notes.append(f"  CUDA available     : {cuda_available}")

    if not cuda_available:
        return (
            CheckResult(
                name="PyTorch & GPU",
                status="FAIL",
                detail=(
                    "CUDA GPU is NOT available to PyTorch. MedGemma 2 E4B, Pillar0-HeadCT, "
                    "and nnU-Net v2 require an NVIDIA CUDA GPU for practical inference/training."
                ),
            ),
            notes,
        )

    device_count = torch.cuda.device_count()
    bf16_supported = bool(torch.cuda.is_bf16_supported())
    for idx in range(device_count):
        props = torch.cuda.get_device_properties(idx)
        vram_gb = props.total_memory / (1024 ** 3)
        notes.append(
            f"  GPU [{idx}]            : {props.name} | VRAM: {vram_gb:.2f} GB | "
            f"Compute: {props.major}.{props.minor}"
        )
    notes.append(f"  bfloat16 supported : {bf16_supported}")

    return (
        CheckResult(
            name="PyTorch & GPU",
            status="PASS",
            detail=f"Detected {device_count} CUDA GPU(s) via PyTorch {torch_ver}.",
        ),
        notes,
    )


def _check_package(
    import_name: str,
    label: str,
    expected_version: Optional[str] = None,
    required: bool = True,
) -> CheckResult:
    """Import a single Python package and report its exact version or import error."""
    try:
        mod = importlib.import_module(import_name)
        version = getattr(mod, "__version__", "installed (version attribute not exposed)")
        if expected_version and version != expected_version:
            return CheckResult(
                name=f"Import: {label}",
                status="WARN",
                detail=f"Imported `{import_name}` v{version} (target specified: v{expected_version}).",
            )
        return CheckResult(
            name=f"Import: {label}",
            status="PASS",
            detail=f"Imported `{import_name}` v{version}.",
        )
    except Exception as exc:
        return CheckResult(
            name=f"Import: {label}",
            status="FAIL" if required else "WARN",
            detail=f"Could not import `{import_name}` -> {type(exc).__name__}: {exc}",
        )


def check_core_packages() -> List[CheckResult]:
    """Verify core imaging, segmentation, and LLM libraries."""
    package_specs = [
        ("monai", "MONAI", "1.6.1", True),
        ("nnunetv2", "nnU-Net v2", None, True),
        ("transformers", "Hugging Face Transformers (MedGemma 2)", None, True),
        ("accelerate", "Accelerate", None, True),
        ("totalsegmentator", "TotalSegmentator (Apache-2.0 total)", None, False),
        ("nibabel", "NiBabel (NIfTI)", None, True),
        ("pydicom", "pydicom (DICOM)", None, True),
        ("SimpleITK", "SimpleITK", None, True),
        ("skimage", "scikit-image", None, True),
        ("numpy", "NumPy", None, True),
        ("scipy", "SciPy", None, True),
        ("PIL", "Pillow (Key Slice PNGs)", None, True),
        ("pydantic", "Pydantic (Report Schema)", None, True),
        ("reportlab", "ReportLab (PDF Export)", None, False),
        ("huggingface_hub", "Hugging Face Hub", None, True),
        ("bitsandbytes", "bitsandbytes (8-bit MedGemma)", None, True),
        ("streamlit", "Streamlit (UI option)", None, False),
    ]
    return [
        _check_package(import_name, label, expected_version, required)
        for import_name, label, expected_version, required in package_specs
    ]


def check_workspace_layout() -> Tuple[CheckResult, List[str]]:
    """Verify project folder structure and import status of implemented modules."""
    required_dirs = ["config", "pipeline", "ui", "tests"]
    missing_dirs = [d for d in required_dirs if not (PROJECT_ROOT / d).is_dir()]

    module_checks = [
        ("pipeline/input_gate.py", "pipeline.input_gate"),
        ("pipeline/numeric_guard.py", "pipeline.numeric_guard"),
        ("pipeline/audit_logger.py", "pipeline.audit_logger"),
        ("pipeline/dicom_ingest.py", "pipeline.dicom_ingest"),
        ("pipeline/ingest_preprocess.py", "pipeline.ingest_preprocess"),
        ("pipeline/lesion_analysis.py", "pipeline.lesion_analysis"),
        ("pipeline/hu_biomarkers.py", "pipeline.hu_biomarkers"),
        ("pipeline/visualize.py", "pipeline.visualize"),
        ("pipeline/segment_measure.py", "pipeline.segment_measure"),
        ("pipeline/nnunet_baseline.py", "pipeline.nnunet_baseline"),
        ("pipeline/adapters/vista3d_adapter.py", "pipeline.adapters.vista3d_adapter"),
        ("pipeline/consensus_engine.py", "pipeline.consensus_engine"),
        ("pipeline/report_drafter.py", "pipeline.report_drafter"),
        ("pipeline/report_exporter.py", "pipeline.report_exporter"),
        ("pipeline/run_end_to_end.py", "pipeline.run_end_to_end"),
        ("agents/merlin_screener.py", "agents.merlin_screener"),
        ("scripts/fetch_sample_ct.py", "scripts.fetch_sample_ct"),
        ("scripts/run_batch_validation.py", "scripts.run_batch_validation"),
        ("ui/app.py", "ui.app"),
    ]
    notes: List[str] = []
    import_failures: List[str] = []

    for rel_path, module_name in module_checks:
        exists = (PROJECT_ROOT / rel_path).is_file()
        if not exists:
            notes.append(f"  {rel_path:<32} : Not yet created (planned for a later phase)")
            continue
        if module_name:
            try:
                importlib.import_module(module_name)
                notes.append(f"  {rel_path:<32} : Present & importable")
            except Exception as exc:
                notes.append(
                    f"  {rel_path:<32} : Present, import failed -> {type(exc).__name__}: {exc}"
                )
                import_failures.append(f"{module_name} ({type(exc).__name__}: {exc})")
        else:
            notes.append(f"  {rel_path:<32} : Present")

    try:
        importlib.import_module("pipeline")
    except Exception as exc:
        return (
            CheckResult(
                name="Workspace Layout",
                status="FAIL",
                detail=f"Failed to import `pipeline` package -> {type(exc).__name__}: {exc}",
            ),
            notes,
        )

    if missing_dirs:
        return (
            CheckResult(
                name="Workspace Layout",
                status="FAIL",
                detail=f"Missing required directories: {', '.join(missing_dirs)}",
            ),
            notes,
        )

    if import_failures:
        return (
            CheckResult(
                name="Workspace Layout",
                status="FAIL",
                detail="Project module import failed: " + "; ".join(import_failures),
            ),
            notes,
        )

    return (
        CheckResult(
            name="Workspace Layout",
            status="PASS",
            detail="Core directories exist and all implemented pipeline modules import cleanly.",
        ),
        notes,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify environment, GPU, configuration, and imports for the Radiology AI Workflow."
    )
    parser.add_argument(
        "--create-dirs",
        action="store_true",
        help="Create configured local/Drive data, weights, and nnU-Net folders before checking.",
    )
    args = parser.parse_args()

    print("=" * 72)
    print("Multi-Agent Radiology AI Workflow — Environment & Module Smoke Test")
    print("=" * 72)

    results: List[CheckResult] = []
    section_notes: dict[str, List[str]] = {}

    results.append(check_python_environment())

    layout_res, layout_notes = check_workspace_layout()
    results.append(layout_res)
    section_notes[layout_res.name] = layout_notes

    cfg_res, cfg_notes = check_config_and_nnunet_env(create_dirs=args.create_dirs)
    results.append(cfg_res)
    section_notes[cfg_res.name] = cfg_notes

    gpu_res, gpu_notes = check_pytorch_and_gpu()
    results.append(gpu_res)
    section_notes[gpu_res.name] = gpu_notes

    results.extend(check_core_packages())

    for res in results:
        print(f"[{res.status:4s}] {res.name}: {res.detail}")
        for note in section_notes.get(res.name, []):
            print(note)

    fail_count = sum(1 for r in results if r.status == "FAIL")
    warn_count = sum(1 for r in results if r.status == "WARN")
    pass_count = sum(1 for r in results if r.status == "PASS")

    print("-" * 72)
    print(f"Summary: {pass_count} PASS | {warn_count} WARN | {fail_count} FAIL")
    if fail_count > 0:
        print(
            "Smoke test FAILED. Review the exact [FAIL] messages above and install "
            "missing dependencies or enable a CUDA GPU."
        )
        return 1

    print("Smoke test PASSED. Environment is ready for GPU inference.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
