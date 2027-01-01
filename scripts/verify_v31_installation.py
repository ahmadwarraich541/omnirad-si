"""
Environment, Weight & Clinical Runtime Audit Script (`scripts/verify_v31_installation.py`, v3.1).

Supports both local Windows (`G:\\My Drive\\radiology_research\\weights`) and Google Colab
(`/content/drive/MyDrive/radiology_research/weights`) without modifying any protected weights.
Verifies:
  1. `google/medgemma-2-E4B-it` (`weights/medgemma-2-E4B-it`, Gemma 4 architecture, safetensors, tokenizer)
  2. `nvidia/NV-Segment-CT` (`weights/vista3d_ct`, CT-only VISTA-3D, license metadata, zero MRI)
  3. `MONAI wholeBody_ct_segmentation` (`weights/monai_bundles/wholeBody_ct_segmentation`)
  4. `YalaLab/Pillar0-HeadCT` (`weights/pillar0_head_ct` or HF cache + exact download hint)
  5. `nnU-Net v2` (`nnunetv2`) + registry slots (`weights/nnunet_models/head_ich`, `abdomen`)
  6. `TotalSegmentator` (Apache-2.0 `total` task) & `merlin-vlm` (`stanfordmimi/Merlin`)
  7. Runtime package versions & optional CUDA 4-bit smoke check (`--gpu-smoke`)
"""

from __future__ import annotations

import argparse
import gc
import importlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def resolve_weights_root(explicit_root: Optional[str] = None) -> Path:
    """Resolve weights root across explicit CLI arg, env var, Colab Drive, or Windows Drive."""
    candidates: List[Path] = []
    if explicit_root:
        candidates.append(Path(explicit_root))
    env_w = os.environ.get("RADIOLOGY_WEIGHTS_ROOT", "").strip()
    if env_w:
        candidates.append(Path(env_w))
    candidates.extend(
        [
            Path("/content/drive/MyDrive/radiology_research/weights"),
            Path(r"G:\My Drive\radiology_research\weights"),
            Path(__file__).resolve().parent.parent / "weights",
        ]
    )
    for cand in candidates:
        if cand.is_dir():
            return cand
    return candidates[0]


def _pkg_status(pkg_name: str, import_name: Optional[str] = None) -> Tuple[str, str]:
    mod_name = import_name or pkg_name
    if importlib.util.find_spec(mod_name) is None:
        return "WARN", f"not installed ({pkg_name})"
    try:
        mod = importlib.import_module(mod_name)
        ver = getattr(mod, "__version__", "installed")
        return "PASS", str(ver)
    except Exception as exc:
        return "WARN", f"import error: {type(exc).__name__}"


def audit_medgemma2_weights(weights_root: Path) -> Tuple[str, str]:
    """Verify MedGemma 2 E4B (`Gemma4ForConditionalGeneration`) config, shards & tokenizer."""
    mg_dir = weights_root / "medgemma-2-E4B-it"
    if not mg_dir.is_dir():
        return (
            "FAIL",
            f"Missing directory `{mg_dir}`. Run: huggingface-cli download google/medgemma-2-E4B-it --local-dir \"{mg_dir}\"",
        )

    cfg_path = mg_dir / "config.json"
    if not cfg_path.is_file():
        return "FAIL", f"Missing `config.json` in `{mg_dir}`."

    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return "FAIL", f"Corrupt `config.json` ({type(exc).__name__}: {exc})."

    archs = cfg.get("architectures") or []
    mtype = str(cfg.get("model_type", ""))
    is_gemma4 = any("Gemma4" in str(a) for a in archs) or "gemma4" in mtype.lower()
    if not is_gemma4:
        return "FAIL", f"Expected Gemma 4 / MedGemma 2 architecture, got architectures={archs}, model_type={mtype!r}."

    # Check single or sharded safetensors completeness
    single_st = mg_dir / "model.safetensors"
    index_st = mg_dir / "model.safetensors.index.json"
    total_bytes = 0
    if single_st.is_file():
        total_bytes = single_st.stat().st_size
        shard_desc = f"1 safetensors file ({total_bytes / (1024 ** 3):.2f} GB)"
        if total_bytes < 1024 * 1024:
            return "FAIL", f"`model.safetensors` is incomplete ({total_bytes} bytes)."
    elif index_st.is_file():
        idx_data = json.loads(index_st.read_text(encoding="utf-8"))
        weight_map = idx_data.get("weight_map") or {}
        shards = sorted(set(weight_map.values()))
        missing = [s for s in shards if not (mg_dir / s).is_file()]
        if missing:
            return "FAIL", f"Missing safetensors shards: {missing[:4]}"
        total_bytes = sum((mg_dir / s).stat().st_size for s in shards)
        shard_desc = f"{len(shards)} shards ({total_bytes / (1024 ** 3):.2f} GB)"
    else:
        return "FAIL", f"No `model.safetensors` or `model.safetensors.index.json` found in `{mg_dir}`."

    req_tok = ("tokenizer.json", "tokenizer_config.json", "processor_config.json")
    missing_tok = [f for f in req_tok if not (mg_dir / f).is_file()]
    if missing_tok:
        return "FAIL", f"Missing tokenizer/processor files: {missing_tok}"

    return "PASS", f"arch={archs[0] if archs else mtype}, {shard_desc}, tokenizer/processor OK"


def audit_vista3d_ct_weights(weights_root: Path) -> Tuple[str, str]:
    """Verify VISTA-3D CT-only (`nvidia/NV-Segment-CT`) weights, license metadata & CT-only guard."""
    v_dir = weights_root / "vista3d_ct"
    if not v_dir.is_dir():
        return (
            "FAIL",
            f"Missing `{v_dir}`. Run: huggingface-cli download nvidia/NV-Segment-CT --local-dir \"{v_dir}\"",
        )

    cfg_path = v_dir / "config.json"
    if not cfg_path.is_file():
        return "FAIL", f"Missing `config.json` in `{v_dir}`."
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    modality = str(cfg.get("modality", "")).lower()
    if modality != "ct":
        return "FAIL", f"Expected CT-only modality='ct', found {modality!r}."

    # Inspect readme/license files without modifying them
    lic_text = ""
    for fname in ("LICENSE", "README.md", "data_license.txt"):
        fp = v_dir / fname
        if fp.is_file():
            lic_text += fp.read_text(encoding="utf-8", errors="ignore").lower() + "\n"
    if "mri" in str(v_dir).lower() or "ctmr" in str(cfg).lower():
        return "FAIL", "Non-CT / multimodal MR checkpoint detected; MRI models are forbidden."

    pretrained_dir = v_dir / "vista3d_pretrained_model"
    has_ckpt = pretrained_dir.is_dir() and any(pretrained_dir.rglob("*.pt")) if pretrained_dir.is_dir() else any(v_dir.rglob("*.pt"))
    lic_ok = ("nvidia" in lic_text or "apache" in lic_text)
    if not has_ckpt:
        return "WARN", f"CT config verified (`modality=ct`), license_ok={lic_ok}, no `.pt` shard detected under `{v_dir}`."
    return "PASS", f"CT-only (`modality=ct`), license_ok={lic_ok}, pretrained `.pt` present (MONAI Label annotation only)"


def audit_monai_wholebody(weights_root: Path) -> Tuple[str, str]:
    wb_dir = weights_root / "monai_bundles" / "wholeBody_ct_segmentation"
    if not wb_dir.is_dir():
        return "FAIL", f"Missing `{wb_dir}`."
    has_cfg = (wb_dir / "configs" / "inference.json").is_file()
    has_pt = (wb_dir / "models" / "model.pt").is_file()
    if has_cfg and has_pt:
        size_mb = (wb_dir / "models" / "model.pt").stat().st_size / (1024 ** 2)
        return "PASS", f"configs/inference.json + models/model.pt ({size_mb:.1f} MB)"
    return "WARN", f"Directory exists at `{wb_dir}`, inference.json={has_cfg}, model.pt={has_pt}"


def audit_pillar0_head_ct(weights_root: Path) -> Tuple[str, str]:
    p_dir = weights_root / "pillar0_head_ct"
    if p_dir.is_dir() and any(p_dir.iterdir()):
        return "PASS", f"Cached locally at `{p_dir}`"
    hf_hub = weights_root / "hf_cache" / "hub"
    if hf_hub.is_dir() and any("Pillar0-HeadCT" in p.name for p in hf_hub.iterdir()):
        return "PASS", f"Cached in HF hub `{hf_hub}`"
    return (
        "WARN",
        f"Not cached locally yet. 1-time download: `huggingface-cli download YalaLab/Pillar0-HeadCT --local-dir \"{p_dir}\"`",
    )


def audit_nnunet_registry(weights_root: Path) -> Tuple[str, str]:
    pkg_st, pkg_det = _pkg_status("nnunetv2")
    head_dir = weights_root / "nnunet_models" / "head_ich"
    abd_dir = weights_root / "nnunet_models" / "abdomen"
    head_ok = head_dir.is_dir() and any(head_dir.iterdir())
    abd_ok = abd_dir.is_dir() and any(abd_dir.iterdir())
    if pkg_st == "PASS" and (head_ok or abd_ok):
        return "PASS", f"nnunetv2={pkg_det}; head_ich={head_ok}, abdomen={abd_ok}"
    return (
        "WARN",
        f"nnunetv2={pkg_det}; checkpoint slots head_ich={head_ok} (`{head_dir}`), abdomen={abd_ok} (`{abd_dir}`)",
    )


def run_gpu_smoke_test(weights_root: Path) -> Tuple[str, str]:
    try:
        import torch
    except ImportError:
        return "WARN", "PyTorch not installed in current Python environment"
    if not torch.cuda.is_available():
        return "WARN", "No CUDA GPU detected (CPU workstation mode)"

    name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    try:
        import transformers
        from transformers import AutoProcessor, BitsAndBytesConfig

        model_cls = getattr(
            transformers,
            "AutoModelForMultimodalLM",
            getattr(transformers, "AutoModelForImageTextToText", None),
        )
        mg_dir = weights_root / "medgemma-2-E4B-it"
        if not mg_dir.is_dir() or model_cls is None:
            return "WARN", f"GPU `{name}` ({vram_gb:.2f} GB) ready; MedGemma 2 weights/AutoModel unavailable"

        bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        _ = AutoProcessor.from_pretrained(str(mg_dir), local_files_only=True)
        mdl = model_cls.from_pretrained(str(mg_dir), local_files_only=True, device_map="auto", quantization_config=bnb_cfg)
        peak_gb = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
        del mdl
        gc.collect()
        torch.cuda.empty_cache()
        return "PASS", f"GPU `{name}` ({vram_gb:.2f} GB); MedGemma 2 E4B 4-bit smoke peak={peak_gb:.2f} GB"
    except Exception as exc:
        return "FAIL", f"GPU `{name}` ({vram_gb:.2f} GB) smoke test failed: {type(exc).__name__}: {exc}"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Verify v3.1 Clinical CT weights and runtime environment.")
    parser.add_argument("--weights-root", default=None, help="Override weights root directory.")
    parser.add_argument("--gpu-smoke", action="store_true", help="Run live CUDA 4-bit load/unload smoke check.")
    args = parser.parse_args(argv)

    weights_root = resolve_weights_root(args.weights_root)
    print(f"Radiology Co-Pilot v3.1 Environment & Weight Audit")
    print(f"Weights Root : {weights_root} (exists={weights_root.is_dir()})")
    print(f"Python       : {sys.version.split()[0]}")
    print("-" * 100)

    checks: List[Tuple[str, str, str]] = []
    checks.append(("MedGemma 2 E4B (Gemma 4)", *audit_medgemma2_weights(weights_root)))
    checks.append(("VISTA-3D CT-Only (MONAI Label)", *audit_vista3d_ct_weights(weights_root)))
    checks.append(("MONAI wholeBody_ct_segmentation", *audit_monai_wholebody(weights_root)))
    checks.append(("YalaLab/Pillar0-HeadCT", *audit_pillar0_head_ct(weights_root)))
    checks.append(("nnU-Net v2 + Checkpoint Slots", *audit_nnunet_registry(weights_root)))

    for label, pkg, imp in (
        ("TotalSegmentator (Apache-2.0 total)", "TotalSegmentator", "totalsegmentator"),
        ("Stanford Merlin 3D (merlin-vlm)", "merlin-vlm", "merlin"),
        ("transformers (>=4.51)", "transformers", "transformers"),
        ("bitsandbytes", "bitsandbytes", "bitsandbytes"),
        ("monai", "monai", "monai"),
        ("pydicom", "pydicom", "pydicom"),
        ("SimpleITK", "SimpleITK", "SimpleITK"),
        ("highdicom", "highdicom", "highdicom"),
        ("dicomweb-client", "dicomweb-client", "dicomweb_client"),
    ):
        st, det = _pkg_status(pkg, imp)
        checks.append((label, st, det))

    if args.gpu_smoke:
        checks.append(("CUDA 4-bit Load/Unload Smoke", *run_gpu_smoke_test(weights_root)))
    else:
        try:
            import torch

            if torch.cuda.is_available():
                name = torch.cuda.get_device_name(0)
                vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
                checks.append(("CUDA Runtime", "PASS", f"{name} ({vram:.2f} GB VRAM)"))
            else:
                checks.append(("CUDA Runtime", "WARN", "No CUDA GPU detected in this session"))
        except ImportError:
            checks.append(("CUDA Runtime", "WARN", "PyTorch not installed in local CPU session"))

    print(f"{'Component':<38} | {'Status':<6} | Detail")
    print("-" * 100)
    fails = 0
    for name, st, detail in checks:
        if st == "FAIL":
            fails += 1
        print(f"{name:<38} | {st:<6} | {detail}")
    print("-" * 100)
    return 1 if fails > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
