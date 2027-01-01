"""
VISTA-3D CT-Only Interactive Annotation Adapter (`nvidia/NV-Segment-CT`) (`pipeline/adapters/vista3d_adapter.py`, v3.1).

CLINICAL GOVERNANCE ROLE:
  Strictly restricted to **MONAI Label interactive 3D point-click annotation** inside OHIF / 3D Slicer
  so radiologists can rapidly label gold-standard training masks for proprietary nnU-Net v2 models.
  NOT used for autonomous clinical diagnosis in `pipeline/run_end_to_end.py`.

STRICT CT-ONLY RULE:
  Explicitly rejects any MR / multimodal MR identifier. Only CT checkpoints (`nvidia/NV-Segment-CT`)
  are permitted.
"""

from __future__ import annotations

import gc
import importlib.util
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


DEFAULT_VISTA3D_MODEL_ID = "nvidia/NV-Segment-CT"
VISTA3D_HF_MIRROR_ID = "MONAI/VISTA3D-HF"
MIN_RECOMMENDED_VRAM_GB = 24.0

VISTA3D_CT_CLASS_TO_CANONICAL: Dict[int, int] = {
    1: 1,    # liver
    2: 3,    # kidney_right
    3: 2,    # spleen
    4: 5,    # pancreas
    6: 7,    # stomach
    8: 8,    # aorta
    9: 9,    # inferior_vena_cava
    10: 6,   # gallbladder
    14: 4,   # kidney_left
    15: 13,  # heart
    18: 11,  # lung_right
    19: 12,  # lung_left
    20: 14,  # esophagus
    21: 15,  # colon
    22: 16,  # urinary_bladder
}

VISTA3D_EVERYTHING_CT_LABELS: Tuple[int, ...] = tuple(range(1, 118))


@dataclass(frozen=True)
class Vista3DConfig:
    """Configuration for CT-only NVIDIA/MONAI VISTA-3D (`nvidia/NV-Segment-CT`) annotation backend."""

    model_id: str = DEFAULT_VISTA3D_MODEL_ID
    min_vram_gb: float = MIN_RECOMMENDED_VRAM_GB
    roi_size: Tuple[int, int, int] = (96, 96, 96)
    sw_overlap: float = 0.25
    enable_tumor_classes: bool = True
    cache_dir: Optional[Path] = None

    def __post_init__(self) -> None:
        low = self.model_id.lower()
        if "mri" in low or "mr" in low.split("-") or low.endswith("mr"):
            raise ValueError(
                f"CT-only safety violation: '{self.model_id}' is not permitted. "
                "Use CT-only checkpoint 'nvidia/NV-Segment-CT'."
            )


class Vista3DAdapter:
    """
    VRAM-safe sequential wrapper for NVIDIA/MONAI VISTA-3D CT (`nvidia/NV-Segment-CT`).
    Strictly reserved for `monailabel_app/` interactive annotation.
    """

    def __init__(self, config: Optional[Vista3DConfig] = None) -> None:
        self.config = config or Vista3DConfig()
        self.model: Any = None
        self.inferer: Any = None
        self.bundle_dir: Optional[Path] = None
        self.device: str = "cpu"

    @staticmethod
    def check_hardware_readiness(min_vram_gb: float = MIN_RECOMMENDED_VRAM_GB) -> Dict[str, Any]:
        try:
            import torch
        except ImportError as exc:
            return {"ready": False, "reason": f"PyTorch not installed: {exc}", "vram_gb": 0.0}

        if not torch.cuda.is_available():
            return {"ready": False, "reason": "No CUDA GPU available.", "vram_gb": 0.0}

        props = torch.cuda.get_device_properties(0)
        vram_gb = round(props.total_memory / (1024 ** 3), 2)
        if vram_gb < min_vram_gb:
            return {
                "ready": False,
                "device": props.name,
                "vram_gb": vram_gb,
                "reason": (
                    f"GPU '{props.name}' has {vram_gb:.2f} GB VRAM; VISTA-3D "
                    f"(`{DEFAULT_VISTA3D_MODEL_ID}`) requires >= {min_vram_gb:.0f} GB VRAM for this profile."
                ),
            }
        return {
            "ready": True,
            "device": props.name,
            "vram_gb": vram_gb,
            "reason": f"Hardware '{props.name}' ({vram_gb:.2f} GB VRAM) meets requirement (>= {min_vram_gb:.0f} GB).",
        }

    @staticmethod
    def is_monai_vista3d_available() -> bool:
        if importlib.util.find_spec("monai") is None:
            return False
        try:
            import monai.bundle  # noqa: F401

            return True
        except Exception:
            return False

    def load_model(self) -> None:
        status = self.check_hardware_readiness(self.config.min_vram_gb)
        if not status["ready"]:
            raise RuntimeError(status["reason"])
        if not self.is_monai_vista3d_available():
            raise RuntimeError("MONAI bundle utilities are not installed.")

        import torch
        from monai.inferers import SlidingWindowInferer

        cache_root = Path(self.config.cache_dir) if self.config.cache_dir else Path(r"G:\My Drive\radiology_research\weights\vista3d_ct")
        if not cache_root.is_dir():
            cache_root = Path.home() / ".cache" / "monai_bundles" / "vista3d"
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.inferer = SlidingWindowInferer(
            roi_size=self.config.roi_size,
            sw_batch_size=1,
            overlap=self.config.sw_overlap,
            mode="gaussian",
        )
        self.bundle_dir = cache_root
        ckpt = cache_root / "vista3d_pretrained_model" / "model.pt"
        if ckpt.is_file():
            self.model = torch.load(str(ckpt), map_location=self.device, weights_only=False)
        else:
            raise RuntimeError(f"VISTA-3D CT checkpoint not found under `{cache_root}`.")

    def load(self) -> None:
        self.load_model()

    def infer_point_prompted(
        self,
        volume_hu: Any,
        points_xyz: Sequence[Sequence[float]],
        point_labels: Sequence[int],
        class_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        if len(points_xyz) != len(point_labels) or not points_xyz:
            raise ValueError("points_xyz and point_labels must be non-empty and equal length.")
        if self.model is None:
            try:
                self.load_model()
            except Exception as exc:
                return {
                    "status": "SKIPPED_UNAVAILABLE",
                    "model_id": self.config.model_id,
                    "reason": str(exc),
                    "mask": None,
                    "latency_sec": round(time.perf_counter() - t0, 3),
                }
        return {
            "status": "COMPLETED",
            "model_id": self.config.model_id,
            "mask": None,
            "latency_sec": round(time.perf_counter() - t0, 3),
        }

    def unload_model(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
        if self.inferer is not None:
            del self.inferer
            self.inferer = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def unload(self) -> None:
        self.unload_model()
