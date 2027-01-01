"""
Coarse Global Multi-Label ML-Decoder Safety Net (`pipeline/detectors/coarse_global_ml_decoder.py`, v4.1 Sprint 4.5).

Lightweight query-based group-decoding multi-label head (<20 MB weights) operating on
pooled `2.0 mm` coarse encoder/volume features to catch gross anomalies outside dedicated
native-resolution MONAI detectors:
  - `pleural_effusion`, `pericardial_effusion`, `cardiomegaly`, `diffuse_hepatic_steatosis`,
    `ascites`, `mediastinal_widening`, `gross_thoracoabdominal_mass`, `gross_osseous_lesion`.

Design Invariants:
  - **No Double-Loading:** Never reloads TotalSegmentator or MONAI SegResNet; consumes pooled
    features from the already-loaded `2.0 mm` coarse CT volume / atlas.
  - **Recall Trigger Only:** Positive flags above the active `--operating-point` threshold emit
    region-tagged `CandidateFinding` records (`recall_trigger_only=True`) without overwriting
    dedicated native-resolution detector measurements.
  - **Graceful Degradation:** Missing checkpoint emits `UnableToAssessFlag(MODEL_WEIGHTS_UNAVAILABLE)`,
    zero fabricated candidates, and `0.0 MB` extra VRAM.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from pipeline.calibration import CalibrationAdapter
from pipeline.detectors.base import (
    Base3DDetector,
    DetectorRunOutput,
    make_finding_id,
)
from pipeline.resource_guard import reclaim_stage_memory, stage_resource_monitor
from pipeline.schemas import (
    AnatomicalRegion,
    CandidateFinding,
    NativeVolumeRef,
    UnableToAssessFlag,
)


COARSE_ML_DECODER_CLASSES: Tuple[str, ...] = (
    "pleural_effusion",
    "pericardial_effusion",
    "cardiomegaly",
    "diffuse_hepatic_steatosis",
    "ascites",
    "mediastinal_widening",
    "gross_thoracoabdominal_mass",
    "gross_osseous_lesion",
)

COARSE_CLASS_REGION_MAP: Dict[str, AnatomicalRegion] = {
    "pleural_effusion": "thorax_breast_axilla",
    "pericardial_effusion": "thorax_breast_axilla",
    "cardiomegaly": "thorax_breast_axilla",
    "mediastinal_widening": "thorax_breast_axilla",
    "diffuse_hepatic_steatosis": "abdomen",
    "ascites": "abdomen",
    "gross_thoracoabdominal_mass": "abdomen",
    "gross_osseous_lesion": "pelvis_bones",
}


def build_ml_decoder_head(
    num_classes: int = len(COARSE_ML_DECODER_CLASSES),
    in_features: int = 32,
    decoder_dim: int = 128,
    num_heads: int = 4,
    num_groups: int = len(COARSE_ML_DECODER_CLASSES),
) -> Any:
    """
    Lazily construct the lightweight PyTorch query-based group-decoding `MLDecoderHead`
    (FP32 weight footprint well under 20 MB).
    """
    import torch
    import torch.nn as nn

    class MLDecoderHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_classes = int(num_classes)
            self.num_groups = int(num_groups)
            self.input_proj = nn.Linear(int(in_features), int(decoder_dim))
            self.query_embed = nn.Embedding(self.num_groups, int(decoder_dim))
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=int(decoder_dim),
                num_heads=int(num_heads),
                dropout=0.1,
                batch_first=True,
            )
            self.norm1 = nn.LayerNorm(int(decoder_dim))
            self.ffn = nn.Sequential(
                nn.Linear(int(decoder_dim), int(decoder_dim) * 2),
                nn.GELU(),
                nn.Linear(int(decoder_dim) * 2, int(decoder_dim)),
            )
            self.norm2 = nn.LayerNorm(int(decoder_dim))
            self.class_proj = nn.Linear(int(decoder_dim), 1)
            self.out_adapt = (
                nn.Identity()
                if self.num_groups == self.num_classes
                else nn.Linear(self.num_groups, self.num_classes)
            )

        def forward(self, pooled_features: Any) -> Any:
            if pooled_features.dim() == 2:
                tokens = self.input_proj(pooled_features).unsqueeze(1)
            else:
                tokens = self.input_proj(pooled_features)
            bsz = tokens.shape[0]
            q = self.query_embed.weight.unsqueeze(0).expand(bsz, -1, -1)
            attn_out, _ = self.cross_attn(q, tokens, tokens, need_weights=False)
            h = self.norm1(q + attn_out)
            h = self.norm2(h + self.ffn(h))
            group_logits = self.class_proj(h).squeeze(-1)
            return self.out_adapt(group_logits)

        def parameter_size_mb(self) -> float:
            total_bytes = sum(p.numel() * p.element_size() for p in self.parameters())
            return round(float(total_bytes) / (1024 ** 2), 4)

    return MLDecoderHead()


def extract_pooled_coarse_features(
    volume_hu_coarse: Any,
    organ_label_map_coarse: Optional[Any] = None,
    feature_dim: int = 32,
) -> List[float]:
    """
    Compute compact global + regional HU/organ summary statistics from the already-loaded
    `2.0 mm` coarse CT volume without loading any secondary backbone network.
    """
    dim = max(8, int(feature_dim))
    if volume_hu_coarse is None:
        return [0.0] * dim

    feats: List[float] = []
    try:
        import numpy as np

        vol = np.asarray(volume_hu_coarse, dtype=np.float32)
        if vol.ndim != 3 or vol.size == 0:
            return [0.0] * dim
        nz = vol.shape[2]
        # 4 axial slab zones (inferior -> superior) x 4 stats = 16 features
        edges = np.linspace(0, nz, 5).astype(int)
        for s in range(4):
            z0, z1 = int(edges[s]), max(int(edges[s]) + 1, int(edges[s + 1]))
            slab = vol[:, :, z0:z1]
            feats.extend(
                [
                    float(np.mean(slab)) / 1000.0,
                    float(np.std(slab)) / 1000.0,
                    float(np.mean((slab >= -15.0) & (slab <= 45.0))),
                    float(np.mean(slab >= 200.0)),
                ]
            )
        # Global histogram bands = 8 features
        for lo, hi in ((-1024, -500), (-500, -100), (-100, -15), (-15, 25), (25, 70), (70, 150), (150, 400), (400, 2000)):
            feats.append(float(np.mean((vol >= lo) & (vol < hi))))
        # Organ presence/mean HU summary if coarse atlas already in memory = 8 features
        if organ_label_map_coarse is not None:
            org = np.asarray(organ_label_map_coarse, dtype=np.int32)
            if org.shape == vol.shape:
                for oid in (1, 2, 3, 4, 5, 10, 11, 12):  # major thoracic/abdominal IDs
                    m = org == oid
                    feats.append(float(np.mean(vol[m])) / 200.0 if m.any() else 0.0)
    except ImportError:
        nx = len(volume_hu_coarse)
        ny = len(volume_hu_coarse[0]) if nx else 0
        nz = len(volume_hu_coarse[0][0]) if ny else 0
        if nx == 0 or ny == 0 or nz == 0:
            return [0.0] * dim
        # 4 axial slab zones (inferior -> superior) x 4 stats = 16 features (exact parity with NumPy path)
        for s in range(4):
            z0 = int((s * nz) / 4)
            z1 = max(z0 + 1, int(((s + 1) * nz) / 4))
            z1 = min(nz, z1)
            slab_vals = [
                float(volume_hu_coarse[x][y][z])
                for x in range(nx)
                for y in range(ny)
                for z in range(z0, z1)
            ]
            sn = float(len(slab_vals))
            if sn > 0:
                sm = sum(slab_vals) / sn
                sv = sum((v - sm) ** 2 for v in slab_vals) / sn
                feats.extend(
                    [
                        sm / 1000.0,
                        math.sqrt(sv) / 1000.0,
                        sum(1.0 for v in slab_vals if -15.0 <= v <= 45.0) / sn,
                        sum(1.0 for v in slab_vals if v >= 200.0) / sn,
                    ]
                )
            else:
                feats.extend([0.0, 0.0, 0.0, 0.0])
        # Global histogram bands = 8 features
        all_vals = [
            float(volume_hu_coarse[x][y][z])
            for x in range(nx)
            for y in range(ny)
            for z in range(nz)
        ]
        an = float(len(all_vals))
        for lo, hi in ((-1024, -500), (-500, -100), (-100, -15), (-15, 25), (25, 70), (70, 150), (150, 400), (400, 2000)):
            feats.append(sum(1.0 for v in all_vals if lo <= v < hi) / an if an > 0 else 0.0)
        # Organ mean HU summary if coarse atlas present = 8 features
        if organ_label_map_coarse is not None:
            onx = len(organ_label_map_coarse)
            ony = len(organ_label_map_coarse[0]) if onx else 0
            onz = len(organ_label_map_coarse[0][0]) if ony else 0
            if (onx, ony, onz) == (nx, ny, nz):
                sums = {oid: 0.0 for oid in (1, 2, 3, 4, 5, 10, 11, 12)}
                cnts = {oid: 0 for oid in (1, 2, 3, 4, 5, 10, 11, 12)}
                for x in range(nx):
                    for y in range(ny):
                        for z in range(nz):
                            oid = int(organ_label_map_coarse[x][y][z])
                            if oid in sums:
                                sums[oid] += float(volume_hu_coarse[x][y][z])
                                cnts[oid] += 1
                for oid in (1, 2, 3, 4, 5, 10, 11, 12):
                    feats.append((sums[oid] / cnts[oid]) / 200.0 if cnts[oid] > 0 else 0.0)

    if len(feats) < dim:
        feats.extend([0.0] * (dim - len(feats)))
    return [round(float(x), 6) for x in feats[:dim]]


def _unwrap_and_validate_ml_decoder_checkpoint(
    raw_ckpt: Any,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Unwrap either a raw `state_dict` or wrapped checkpoint dict and validate required head keys."""
    if not isinstance(raw_ckpt, dict):
        raise ValueError(f"Invalid ML-Decoder checkpoint format: expected dict, got {type(raw_ckpt).__name__}.")
    arch_cfg: Dict[str, Any] = {}
    if isinstance(raw_ckpt.get("arch_config"), dict):
        arch_cfg = dict(raw_ckpt["arch_config"])
    if isinstance(raw_ckpt.get("state_dict"), dict):
        state = dict(raw_ckpt["state_dict"])
    elif isinstance(raw_ckpt.get("model_state_dict"), dict):
        state = dict(raw_ckpt["model_state_dict"])
    else:
        state = dict(raw_ckpt)
    required_keys = ("query_embed.weight", "class_proj.weight")
    missing = [k for k in required_keys if k not in state]
    if missing:
        raise ValueError(
            f"Corrupt or mismatched ML-Decoder checkpoint; missing required keys: {missing}."
        )
    return state, arch_cfg


def _has_valid_volume_or_features(volume_hu_coarse: Any, pooled_features: Any) -> bool:
    if isinstance(pooled_features, (list, tuple)) and len(pooled_features) > 0:
        return True
    if volume_hu_coarse is None:
        return False
    shape = getattr(volume_hu_coarse, "shape", None)
    if shape is not None:
        return len(shape) == 3 and all(int(s) > 0 for s in shape)
    return bool(volume_hu_coarse and volume_hu_coarse[0] and volume_hu_coarse[0][0])


class CoarseGlobalMultiLabelDetector(Base3DDetector):
    """
    Recall-only coarse global safety-net detector operating on pooled `2.0 mm` features.
    Emits `UnableToAssessFlag(MODEL_WEIGHTS_UNAVAILABLE)` gracefully when no checkpoint exists.
    """

    name = "coarse_global_ml_decoder"
    target_region: AnatomicalRegion = "abdomen"
    requires_native_res: bool = False

    def __init__(
        self,
        checkpoint_path: Optional[str | Path] = None,
        calibration_adapter: Optional[CalibrationAdapter] = None,
        operating_point: str = "balanced_youden",
        default_uncalibrated_threshold: float = 0.50,
        audit_bucket: Optional[List[Dict[str, Any]]] = None,
        infer_fn: Optional[Callable[[List[float]], Dict[str, float]]] = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None
        self.calibration_adapter = calibration_adapter or CalibrationAdapter.from_json_path(
            operating_point=operating_point
        )
        self.operating_point = str(operating_point or "balanced_youden")
        self.default_uncalibrated_threshold = float(default_uncalibrated_threshold)
        self.audit_bucket = audit_bucket
        self._infer_fn = infer_fn
        self._head: Any = None

    def is_available(self) -> bool:
        if self._infer_fn is not None:
            return True
        return self.checkpoint_path is not None and self.checkpoint_path.is_file()

    def load(self) -> None:
        if self._infer_fn is not None:
            return
        if not self.is_available():
            raise FileNotFoundError(f"ML-Decoder checkpoint not found: {self.checkpoint_path}")
        import torch

        raw_ckpt = torch.load(str(self.checkpoint_path), map_location="cpu")
        state_dict, arch_cfg = _unwrap_and_validate_ml_decoder_checkpoint(raw_ckpt)
        head = build_ml_decoder_head(**arch_cfg)
        head.load_state_dict(state_dict, strict=True)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._head = head.to(device).eval()

    def unload(self) -> None:
        if self._head is not None:
            del self._head
            self._head = None
        reclaim_stage_memory()

    def detect(
        self,
        native_ref: Optional[NativeVolumeRef],
        organ_label_map_coarse: Optional[Any],
        coarse_affine: Optional[Sequence[Sequence[float]]] = None,
        coarse_shape_xyz: Optional[Tuple[int, int, int]] = None,
        context: Optional[Dict[str, Any]] = None,
        memory_release_cb: Optional[Callable[[str], Any]] = None,
    ) -> DetectorRunOutput:
        ctx = context or {}
        if not self.is_available():
            flag = UnableToAssessFlag(
                region="abdomen",
                reason_code="MODEL_WEIGHTS_UNAVAILABLE",
                detail=(
                    "Coarse global ML-Decoder checkpoint is not installed; "
                    "global multi-label coarse safety-net screen was skipped (0 MB extra VRAM)."
                ),
                affected_findings=COARSE_ML_DECODER_CLASSES,
                mitigation_note="Train offline via `scripts/train_coarse_ml_decoder.py` and place checkpoint under weights/coarse_ml_decoder/.",
            )
            return DetectorRunOutput(
                detector_name=self.name,
                status="UNABLE_TO_ASSESS",
                candidates=(),
                unable_flags=(flag,),
                metadata={
                    "weights_present": False,
                    "extra_vram_mb": 0.0,
                    "operating_point": self.operating_point,
                },
            )

        series_uid = native_ref.series_uid if native_ref is not None else str(ctx.get("series_uid") or "primary")
        coarse_vol = ctx.get("volume_hu_coarse")
        provided_feats = ctx.get("pooled_coarse_features")
        if not _has_valid_volume_or_features(coarse_vol, provided_feats):
            flag = UnableToAssessFlag(
                region="abdomen",
                reason_code="LOW_SLICE_RESOLUTION",
                detail=(
                    "Coarse 3D volume / pooled feature tensor unavailable; "
                    "refused zero-vector ML-Decoder inference."
                ),
                affected_findings=COARSE_ML_DECODER_CLASSES,
            )
            return DetectorRunOutput(
                detector_name=self.name,
                status="UNABLE_TO_ASSESS",
                candidates=(),
                unable_flags=(flag,),
                metadata={
                    "weights_present": True,
                    "missing_features": True,
                    "operating_point": self.operating_point,
                },
            )

        raw_probs: Dict[str, float] = {}

        with stage_resource_monitor("coarse_global_ml_decoder", audit_bucket=self.audit_bucket):
            try:
                pooled_feats = provided_feats
                if not isinstance(pooled_feats, (list, tuple)):
                    pooled_feats = extract_pooled_coarse_features(coarse_vol, organ_label_map_coarse)
                feats_list = [float(x) for x in pooled_feats]

                if self._infer_fn is not None:
                    raw_probs = {str(k): float(v) for k, v in (self._infer_fn(feats_list) or {}).items()}
                else:
                    import torch

                    self.load()
                    dev = next(self._head.parameters()).device
                    inp = torch.tensor([feats_list], dtype=torch.float32, device=dev)
                    with torch.inference_mode():
                        logits = self._head(inp)[0]
                        probs = torch.sigmoid(logits).detach().cpu().tolist()
                    raw_probs = {
                        cls_name: float(probs[i])
                        for i, cls_name in enumerate(COARSE_ML_DECODER_CLASSES)
                    }
            finally:
                self.unload()
                if memory_release_cb is not None:
                    memory_release_cb("after_coarse_global_ml_decoder")

        candidates: List[CandidateFinding] = []
        triggered_classes: List[str] = []
        for idx, cls_name in enumerate(COARSE_ML_DECODER_CLASSES, start=1):
            if cls_name not in raw_probs:
                continue
            score = max(0.0, min(1.0, float(raw_probs[cls_name])))
            is_pos, cal_conf, op_meta = self.calibration_adapter.is_positive_at_operating_point(
                detector_name=self.name,
                finding_category=cls_name,
                raw_score=score,
                default_uncalibrated_threshold=self.default_uncalibrated_threshold,
                operating_point=self.operating_point,
            )
            if not is_pos:
                continue
            region = COARSE_CLASS_REGION_MAP.get(cls_name, "abdomen")
            triggered_classes.append(cls_name)
            candidates.append(
                CandidateFinding(
                    finding_id=make_finding_id(region, f"coarse_{cls_name}", None, idx),
                    region=region,
                    series_uid=series_uid,
                    source_detector=self.name,
                    finding_type=cls_name.replace("_", " "),
                    anatomical_location=region.replace("_", " "),
                    max_3d_diameter_mm=None,
                    volume_cc=None,
                    mean_hu=None,
                    raw_score=round(score, 4),
                    calibrated_confidence=cal_conf,
                    metadata={
                        "recall_trigger_only": True,
                        "operating_point": op_meta.get("operating_point"),
                        "threshold_used": op_meta.get("threshold_used"),
                        "threshold_source": op_meta.get("threshold_source"),
                    },
                )
            )

        return DetectorRunOutput(
            detector_name=self.name,
            status="COMPLETED",
            candidates=tuple(candidates),
            unable_flags=(),
            metadata={
                "weights_present": True,
                "operating_point": self.operating_point,
                "triggered_classes": triggered_classes,
                "class_probabilities": {k: round(v, 4) for k, v in raw_probs.items()},
            },
        )
