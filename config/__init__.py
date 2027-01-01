"""Centralized configuration for the Clinical 3D CT Co-Pilot (v3.1)."""

from .paths import (
    DEFAULT_MEDGEMMA2_E4B_MODEL_ID,
    DEFAULT_ORTHANC_DICOMWEB_URL,
    DEFAULT_PILLAR0_HEAD_CT_MODEL_ID,
    DEFAULT_VISTA3D_CT_MODEL_ID,
    DataPaths,
    NNUNetPaths,
    ProjectConfig,
    WeightPaths,
    load_config,
)
from .profiles import (
    COMPUTE_PROFILES,
    ORCHESTRATOR_MODEL_CHOICES,
    ORCHESTRATOR_MODEL_E4B,
    HardwareProfileSpec,
    get_compute_profile,
    route_3d_vlm_models,
    route_clinical_module,
)

__all__ = [
    "COMPUTE_PROFILES",
    "DEFAULT_MEDGEMMA2_E4B_MODEL_ID",
    "DEFAULT_ORTHANC_DICOMWEB_URL",
    "DEFAULT_PILLAR0_HEAD_CT_MODEL_ID",
    "DEFAULT_VISTA3D_CT_MODEL_ID",
    "DataPaths",
    "HardwareProfileSpec",
    "NNUNetPaths",
    "ORCHESTRATOR_MODEL_CHOICES",
    "ORCHESTRATOR_MODEL_E4B",
    "ProjectConfig",
    "WeightPaths",
    "get_compute_profile",
    "load_config",
    "route_3d_vlm_models",
    "route_clinical_module",
]
