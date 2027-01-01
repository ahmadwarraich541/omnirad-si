"""
Path and environment configuration for the Multi-Agent Radiology AI Workflow.

Supports both:
  1. Local storage (e.g., E:\antigravity\radiology-ai-workflow on Windows)
  2. Google Drive storage (Google Colab mounted at /content/drive/MyDrive/radiology_research)

No dummy paths or synthetic fallbacks are created silently. If Google Drive mode
is enabled without a mounted Drive directory, validation raises a clear error.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional


# Root directory of this repository (parent of the `config/` folder)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Default Hugging Face & Clinical Service identifiers for v3.1 (Commercial-Clean, CT-Only)
DEFAULT_MEDGEMMA_MODEL_ID = "google/medgemma-2-E4B-it"
DEFAULT_MEDGEMMA2_E4B_MODEL_ID = "google/medgemma-2-E4B-it"
DEFAULT_PILLAR0_HEAD_CT_MODEL_ID = "YalaLab/Pillar0-HeadCT"
DEFAULT_VISTA3D_CT_MODEL_ID = "nvidia/NV-Segment-CT"  # Strictly MONAI Label annotation only
DEFAULT_ORTHANC_DICOMWEB_URL = "http://127.0.0.1:8042/dicom-web"
DEFAULT_GDRIVE_ROOT = Path("/content/drive/MyDrive/radiology_research")


def _load_dotenv_file(env_path: Path) -> None:
    """
    Load KEY=VALUE pairs from a .env file into os.environ without overwriting
    variables that are already set in the shell environment.
    Uses only the Python standard library so config works before ML deps install.
    """
    if not env_path.is_file():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass(frozen=True)
class DataPaths:
    """Directories for datasets, medical imaging inputs, preprocessed volumes, outputs, and literature."""

    data_root: Path
    datasets_dir: Path
    raw_studies_dir: Path
    preprocessed_dir: Path
    outputs_dir: Path
    literature_dir: Path


@dataclass(frozen=True)
class WeightPaths:
    """Model identifiers and local/Drive directories for clinical v3.1 CT weights."""

    weights_root: Path
    hf_cache_dir: Path
    medgemma_model_id: str
    medgemma_local_dir: Path
    pillar0_head_model_id: str
    pillar0_head_local_dir: Path
    vista3d_ct_local_dir: Path
    nnunet_models_dir: Path
    totalsegmentator_weights_dir: Path


@dataclass(frozen=True)
class NNUNetPaths:
    """
    Paths required by nnU-Net v2.
    nnU-Net v2 reads these exact three environment variable names:
      - nnUNet_raw
      - nnUNet_preprocessed
      - nnUNet_results
    """

    nnUNet_raw: Path
    nnUNet_preprocessed: Path
    nnUNet_results: Path

    def as_env_dict(self) -> Dict[str, str]:
        """Return the nnU-Net v2 environment variable mapping as strings."""
        return {
            "nnUNet_raw": str(self.nnUNet_raw),
            "nnUNet_preprocessed": str(self.nnUNet_preprocessed),
            "nnUNet_results": str(self.nnUNet_results),
        }

    def apply_to_env(self, overwrite: bool = False) -> Dict[str, str]:
        """Export nnU-Net v2 variables into the current Python process."""
        env_map = self.as_env_dict()
        for key, value in env_map.items():
            if overwrite or key not in os.environ:
                os.environ[key] = value
        return env_map


@dataclass(frozen=True)
class ProjectConfig:
    """Top-level configuration object shared across pipeline, UI, and tests."""

    project_root: Path
    storage_mode: str  # "local" or "gdrive"
    data: DataPaths
    weights: WeightPaths
    nnunet: NNUNetPaths

    def apply_environment(self, overwrite: bool = False) -> Dict[str, str]:
        """
        Apply nnU-Net v2, Hugging Face, and TotalSegmentator cache environment variables to os.environ.
        """
        applied = self.nnunet.apply_to_env(overwrite=overwrite)
        if overwrite or "HF_HOME" not in os.environ:
            os.environ["HF_HOME"] = str(self.weights.hf_cache_dir)
        applied["HF_HOME"] = os.environ["HF_HOME"]
        if overwrite or "TOTALSEG_HOME_DIR" not in os.environ:
            os.environ["TOTALSEG_HOME_DIR"] = str(self.weights.totalsegmentator_weights_dir)
        applied["TOTALSEG_HOME_DIR"] = os.environ["TOTALSEG_HOME_DIR"]
        return applied

    def ensure_directories(self) -> None:
        """
        Create configured storage directories if they do not exist.

        In `gdrive` mode, verifies that the parent Google Drive mount point
        exists first so we never write silently to an unmounted local folder.
        """
        if self.storage_mode == "gdrive":
            gdrive_root = self.data.data_root.parent
            mount_anchor = Path("/content/drive")
            if str(gdrive_root).startswith("/content/drive") and not mount_anchor.exists():
                raise FileNotFoundError(
                    "RADIOLOGY_STORAGE_MODE is set to 'gdrive', but '/content/drive' "
                    "is not mounted. Mount Google Drive first or switch to 'local' mode."
                )

        dirs_to_create = [
            self.data.data_root,
            self.data.datasets_dir,
            self.data.raw_studies_dir,
            self.data.preprocessed_dir,
            self.data.outputs_dir,
            self.data.literature_dir,
            self.weights.weights_root,
            self.weights.hf_cache_dir,
            self.nnunet.nnUNet_raw,
            self.nnunet.nnUNet_preprocessed,
            self.nnunet.nnUNet_results,
        ]
        for directory in dirs_to_create:
            directory.mkdir(parents=True, exist_ok=True)

    def inspect_status(self) -> Dict[str, Dict[str, object]]:
        """Return factual existence status for all configured paths and env vars."""
        return {
            "storage_mode": {"value": self.storage_mode},
            "data_paths": {
                "data_root": {"path": str(self.data.data_root), "exists": self.data.data_root.exists()},
                "datasets_dir": {"path": str(self.data.datasets_dir), "exists": self.data.datasets_dir.exists()},
                "raw_studies_dir": {"path": str(self.data.raw_studies_dir), "exists": self.data.raw_studies_dir.exists()},
                "preprocessed_dir": {"path": str(self.data.preprocessed_dir), "exists": self.data.preprocessed_dir.exists()},
                "outputs_dir": {"path": str(self.data.outputs_dir), "exists": self.data.outputs_dir.exists()},
                "literature_dir": {"path": str(self.data.literature_dir), "exists": self.data.literature_dir.exists()},
            },
            "weight_paths": {
                "weights_root": {"path": str(self.weights.weights_root), "exists": self.weights.weights_root.exists()},
                "hf_cache_dir": {"path": str(self.weights.hf_cache_dir), "exists": self.weights.hf_cache_dir.exists()},
                "medgemma_model_id": {"value": self.weights.medgemma_model_id},
                "medgemma_local_dir": {"path": str(self.weights.medgemma_local_dir), "exists": self.weights.medgemma_local_dir.exists()},
                "pillar0_head_model_id": {"value": self.weights.pillar0_head_model_id},
                "pillar0_head_local_dir": {"path": str(self.weights.pillar0_head_local_dir), "exists": self.weights.pillar0_head_local_dir.exists()},
                "vista3d_ct_local_dir": {"path": str(self.weights.vista3d_ct_local_dir), "exists": self.weights.vista3d_ct_local_dir.exists()},
                "nnunet_models_dir": {"path": str(self.weights.nnunet_models_dir), "exists": self.weights.nnunet_models_dir.exists()},
                "totalsegmentator_weights_dir": {"path": str(self.weights.totalsegmentator_weights_dir), "exists": self.weights.totalsegmentator_weights_dir.exists()},
            },
            "nnunet_env": {
                key: {
                    "configured_path": val,
                    "env_value": os.environ.get(key),
                    "exists": Path(val).exists(),
                }
                for key, val in self.nnunet.as_env_dict().items()
            },
        }


def _resolve_path(env_key: str, default_path: Path) -> Path:
    """Resolve an optional path environment variable with user-home expansion."""
    raw_value = os.environ.get(env_key, "").strip()
    if raw_value:
        return Path(raw_value).expanduser().resolve()
    return default_path.resolve()


def load_config(env_file: Optional[Path] = None, apply_env: bool = True) -> ProjectConfig:
    """
    Build a ProjectConfig from environment variables (and optional .env file).

    Resolution order:
      1. Existing OS environment variables (highest priority)
      2. `.env` in project root or `config/.env` (if present)
      3. Built-in defaults for the chosen storage mode (`local` or `gdrive`)
    """
    if env_file is not None:
        _load_dotenv_file(Path(env_file))
    else:
        _load_dotenv_file(PROJECT_ROOT / ".env")
        _load_dotenv_file(PROJECT_ROOT / "config" / ".env")

    storage_mode = os.environ.get("RADIOLOGY_STORAGE_MODE", "local").strip().lower()
    if storage_mode not in {"local", "gdrive"}:
        raise ValueError(
            f"Unsupported RADIOLOGY_STORAGE_MODE='{storage_mode}'. "
            "Expected 'local' or 'gdrive'."
        )

    if storage_mode == "gdrive":
        base_root = _resolve_path("RADIOLOGY_GDRIVE_ROOT", DEFAULT_GDRIVE_ROOT)
        default_datasets_dir = base_root / "datasets"
        default_literature_dir = base_root / "literature"
    else:
        base_root = PROJECT_ROOT
        default_datasets_dir = base_root / "data"
        # Store research literature alongside the project under E:\antigravity\literature
        default_literature_dir = PROJECT_ROOT.parent / "literature"

    data_root = _resolve_path("RADIOLOGY_DATA_ROOT", base_root / "data")
    datasets_dir = _resolve_path("RADIOLOGY_DATASETS_DIR", default_datasets_dir)
    weights_root = _resolve_path("RADIOLOGY_WEIGHTS_ROOT", base_root / "weights")
    nnunet_root = _resolve_path("RADIOLOGY_NNUNET_ROOT", data_root / "nnunet")

    data_paths = DataPaths(
        data_root=data_root,
        datasets_dir=datasets_dir,
        raw_studies_dir=_resolve_path("RADIOLOGY_RAW_STUDIES_DIR", data_root / "raw_studies"),
        preprocessed_dir=_resolve_path("RADIOLOGY_PREPROCESSED_DIR", data_root / "preprocessed"),
        outputs_dir=_resolve_path("RADIOLOGY_OUTPUTS_DIR", data_root / "outputs"),
        literature_dir=_resolve_path("RADIOLOGY_LITERATURE_DIR", default_literature_dir),
    )

    medgemma_model_id = os.environ.get("MEDGEMMA_MODEL_ID", DEFAULT_MEDGEMMA_MODEL_ID).strip()
    pillar0_model_id = os.environ.get("PILLAR0_HEAD_MODEL_ID", DEFAULT_PILLAR0_HEAD_CT_MODEL_ID).strip()

    weight_paths = WeightPaths(
        weights_root=weights_root,
        hf_cache_dir=_resolve_path("HF_HOME", weights_root / "hf_cache"),
        medgemma_model_id=medgemma_model_id,
        medgemma_local_dir=_resolve_path("MEDGEMMA_LOCAL_DIR", weights_root / "medgemma-2-E4B-it"),
        pillar0_head_model_id=pillar0_model_id,
        pillar0_head_local_dir=_resolve_path("PILLAR0_HEAD_LOCAL_DIR", weights_root / "pillar0_head_ct"),
        vista3d_ct_local_dir=_resolve_path("VISTA3D_CT_LOCAL_DIR", weights_root / "vista3d_ct"),
        nnunet_models_dir=_resolve_path("NNUNET_MODELS_DIR", weights_root / "nnunet_models"),
        totalsegmentator_weights_dir=_resolve_path("TOTALSEG_HOME_DIR", weights_root / "totalsegmentator"),
    )

    nnunet_paths = NNUNetPaths(
        nnUNet_raw=_resolve_path("nnUNet_raw", nnunet_root / "nnUNet_raw"),
        nnUNet_preprocessed=_resolve_path("nnUNet_preprocessed", nnunet_root / "nnUNet_preprocessed"),
        nnUNet_results=_resolve_path("nnUNet_results", nnunet_root / "nnUNet_results"),
    )

    cfg = ProjectConfig(
        project_root=PROJECT_ROOT,
        storage_mode=storage_mode,
        data=data_paths,
        weights=weight_paths,
        nnunet=nnunet_paths,
    )

    if apply_env:
        cfg.apply_environment(overwrite=False)

    return cfg
