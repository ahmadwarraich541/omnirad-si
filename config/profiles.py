"""
Hardware Compute Profiles & Commercial-Clean Clinical Module Routing (`config/profiles.py`, v3.1).

Defines strictly two production hardware profiles (`colab_t4`, `hospital_24gb`) and modular
clinical routing (`head_ich` primary CADt triage, `abdomen` secondary quantitative copilot):
  - Zero non-commercial / research-only models (`BiomedParse`, `CT-CHAT`, `M3D-LaMed`,
    `Med3DVLM`, MRI models, or `26B` 80 GB checkpoints) permitted in production profiles.
  - Strictly English radiologist-to-radiologist decision support only.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Tuple


DEFAULT_MEDGEMMA2_E4B_MODEL_ID = "google/medgemma-2-E4B-it"
DEFAULT_MEDGEMMA2_26B_MOE_MODEL_ID = "google/medgemma-2-26B-A4B-it"
ORCHESTRATOR_MODEL_E4B = "e4b"
ORCHESTRATOR_MODEL_26B_MOE = "26b_moe"
ORCHESTRATOR_MODEL_CHOICES: Tuple[str, ...] = (
    ORCHESTRATOR_MODEL_E4B,
    ORCHESTRATOR_MODEL_26B_MOE,
)
DEFAULT_PILLAR0_HEAD_CT_MODEL_ID = "YalaLab/Pillar0-HeadCT"
DEFAULT_MERLIN_MODEL_ID = "stanfordmimi/Merlin"
DEFAULT_VISTA3D_CT_MODEL_ID = "nvidia/NV-Segment-CT"  # Strictly MONAI Label annotation tool only
DEFAULT_TOTALSEG_TASK = "total"  # Apache-2.0 task ONLY


@dataclass(frozen=True)
class HardwareProfileSpec:
    """Declarative hardware & clinical model specification for a v3.1 compute profile."""

    name: str
    description: str
    vram_budget_gb: float
    system_ram_budget_gb: float
    medgemma_model_id: str
    medgemma_load_in_4bit: bool
    medgemma_dtype: str  # "float16" (T4 4-bit compute) or "bfloat16" (Ampere+ 24GB)
    medgemma_max_soft_tokens: int
    enable_pillar0_head: bool
    enable_nnunet: bool
    enable_totalsegmentator: bool
    totalseg_task: str
    enable_monai_wholebody: bool
    enable_merlin: bool
    target_resample_spacing_mm: float
    enable_pacs_push: bool
    enable_monailabel: bool
    coarse_atlas_spacing_mm: float = 2.0
    enable_dual_resolution: bool = True
    auto_clean_native_cache: bool = True
    enable_breasts_subtask_on_cap: bool = True
    enable_monai_lung_nodule_detector: bool = True
    allow_26b_orchestrator: bool = False
    orchestrator_26b_model_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


COMPUTE_PROFILES: Dict[str, HardwareProfileSpec] = {
    "colab_t4": HardwareProfileSpec(
        name="colab_t4",
        description=(
            "15 GB Colab Tesla T4 / 12.7 GB RAM: Sequential load/unload with 4-bit NF4 "
            "MedGemma 2 E4B (~4.5-5.5 GB VRAM), Pillar0-HeadCT, nnU-Net v2, TotalSegmentator "
            "(`total` Apache-2.0), MONAI WholeBody fallback, and Stanford Merlin."
        ),
        vram_budget_gb=15.0,
        system_ram_budget_gb=12.7,
        medgemma_model_id=DEFAULT_MEDGEMMA2_E4B_MODEL_ID,
        medgemma_load_in_4bit=True,
        medgemma_dtype="float16",
        medgemma_max_soft_tokens=70,
        enable_pillar0_head=True,
        enable_nnunet=True,
        enable_totalsegmentator=True,
        totalseg_task=DEFAULT_TOTALSEG_TASK,
        enable_monai_wholebody=True,
        enable_merlin=True,
        target_resample_spacing_mm=2.0,
        enable_pacs_push=False,
        enable_monailabel=False,
        coarse_atlas_spacing_mm=2.0,
        enable_dual_resolution=True,
        auto_clean_native_cache=True,
        allow_26b_orchestrator=False,
        orchestrator_26b_model_id=None,
    ),
    "hospital_24gb": HardwareProfileSpec(
        name="hospital_24gb",
        description=(
            "24 GB On-Prem Hospital Workstation (RTX 4090 / L4 / L40S): BF16 MedGemma 2 E4B, "
            "Pillar0-HeadCT, nnU-Net v2, TotalSegmentator (`total`), Stanford Merlin, "
            "full Orthanc DICOMweb pull/push, and MONAI Label active-learning server."
        ),
        vram_budget_gb=24.0,
        system_ram_budget_gb=32.0,
        medgemma_model_id=DEFAULT_MEDGEMMA2_E4B_MODEL_ID,
        medgemma_load_in_4bit=False,
        medgemma_dtype="bfloat16",
        medgemma_max_soft_tokens=140,
        enable_pillar0_head=True,
        enable_nnunet=True,
        enable_totalsegmentator=True,
        totalseg_task=DEFAULT_TOTALSEG_TASK,
        enable_monai_wholebody=True,
        enable_merlin=True,
        target_resample_spacing_mm=1.5,
        enable_pacs_push=True,
        enable_monailabel=True,
        coarse_atlas_spacing_mm=2.0,
        enable_dual_resolution=True,
        auto_clean_native_cache=False,
        allow_26b_orchestrator=True,
        orchestrator_26b_model_id=DEFAULT_MEDGEMMA2_26B_MOE_MODEL_ID,
    ),
}


def get_compute_profile(profile_name: str = "colab_t4") -> HardwareProfileSpec:
    """Resolve a validated v3.1 compute profile (`colab_t4` or `hospital_24gb`)."""
    key = str(profile_name or "colab_t4").strip().lower()
    if key not in COMPUTE_PROFILES:
        valid = ", ".join(sorted(COMPUTE_PROFILES.keys()))
        raise ValueError(f"Unsupported v3.1 compute profile '{profile_name}'. Valid profiles: {valid}")
    return COMPUTE_PROFILES[key]


def route_clinical_module(
    module: str = "head_ich",
    profile: str = "colab_t4",
) -> Dict[str, Any]:
    """
    Return the commercial-clean, sequential execution stack for a clinical module:
      - `head_ich` (Module 1 Primary): Input Gate -> Pillar0-HeadCT -> nnU-Net v2 (ICH/IVH/PHE)
        -> MedGemma 2 E4B (Brain 3-window RGB) -> Numeric Guard -> QMS Audit
      - `abdomen`  (Module 2 Secondary): Input Gate + Multi-Series -> TotalSegmentator (Apache-2.0 `total`)
        + MONAI WholeBody fallback -> Merlin + nnU-Net v2 + Deterministic HU Gates
        -> MedGemma 2 E4B (Abdomen 3-window RGB) -> Numeric Guard -> QMS Audit
    """
    spec = get_compute_profile(profile)
    mod = str(module or "head_ich").strip().lower()
    if mod not in {"head_ich", "abdomen", "cap"}:
        raise ValueError(f"Unsupported clinical module '{module}'. Expected 'head_ich', 'abdomen', or 'cap'.")

    if mod == "head_ich":
        return {
            "module": "head_ich",
            "profile": spec.name,
            "pillar0_head": True,
            "nnunet_task": "head_ich",
            "totalsegmentator": False,
            "monai_wholebody": False,
            "merlin": False,
            "medgemma2_mode": "brain",
            "medgemma2_model_id": spec.medgemma_model_id,
        }
    if mod == "cap":
        return {
            "module": "cap",
            "profile": spec.name,
            "pillar0_head": False,
            "nnunet_task": "abdomen",
            "totalsegmentator": bool(spec.enable_totalsegmentator),
            "totalseg_task": DEFAULT_TOTALSEG_TASK,
            "totalseg_breasts": bool(spec.enable_breasts_subtask_on_cap),
            "monai_wholebody": bool(spec.enable_monai_wholebody),
            "monai_lung_nodule_detector": bool(spec.enable_monai_lung_nodule_detector),
            "merlin": bool(spec.enable_merlin),
            "medgemma2_mode": "cap",
            "medgemma2_model_id": spec.medgemma_model_id,
        }
    return {
        "module": "abdomen",
        "profile": spec.name,
        "pillar0_head": False,
        "nnunet_task": "abdomen",
        "totalsegmentator": bool(spec.enable_totalsegmentator),
        "totalseg_task": DEFAULT_TOTALSEG_TASK,
        "totalseg_breasts": False,
        "monai_wholebody": bool(spec.enable_monai_wholebody),
        "monai_lung_nodule_detector": False,
        "merlin": bool(spec.enable_merlin),
        "medgemma2_mode": "abdomen",
        "medgemma2_model_id": spec.medgemma_model_id,
    }


def route_3d_vlm_models(
    region: str = "abdomen",
    lung_volume_cc: Optional[float] = None,
    profile: str = "colab_t4",
) -> Dict[str, bool]:
    """
    v3.1 commercial-clean VLM router: routes abdominal CT to Stanford Merlin (`merlin`)
    while strictly disabling non-commercial / quarantined research VLMs (`ct_chat=False`).
    """
    get_compute_profile(profile)
    reg = str(region or "abdomen").strip().lower()
    use_merlin = reg in {"abdomen", "chest_abdomen", "whole_body", "cap"}
    return {"merlin": use_merlin, "ct_chat": False}
