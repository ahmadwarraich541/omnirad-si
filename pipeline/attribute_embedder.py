"""
Attribute-Aware Finding Embedder — QureRadEmbed Pattern (`pipeline/attribute_embedder.py`, v4.1 Sprint 5).

Pure-Python stdlib module (<50 MB RAM, 0 MB VRAM, millisecond matching) providing:
  - Hard Symbolic Compatibility Gate strictly blocking opposing `laterality` (`left` vs `right`),
    incompatible `organ` compartments, or opposing `polarity` (`present` vs `absent`) BEFORE
    any vector similarity scoring.
  - Deterministic zero-download hashed-slot composite vector fallback (`blake2b` feature hashing)
    plus a clean lazy-loaded plug-in hook for an optional local `sentence_transformers` encoder.
  - Conversion helpers normalizing 3D detections, Stage 4 records, and canonical findings into
    `FindingAttributeRecord`.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from pipeline.schemas import FindingAttributeRecord


_ORGAN_ALIASES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("liver", ("liver", "hepatic", "hepat")),
    ("gallbladder", ("gallbladder", "cholelith", "biliary")),
    ("pancreas", ("pancreas", "pancreatic", "pancrea")),
    ("spleen", ("spleen", "splenic", "splen")),
    ("kidney", ("kidney", "renal", "nephrolith", "hydronephrosis")),
    ("adrenal", ("adrenal",)),
    ("lung", ("lung", "pulmonary", "bronch", "lobar")),
    ("pleura", ("pleura", "pleural")),
    ("pericardium", ("pericard",)),
    ("heart", ("heart", "cardiac", "cardiomegaly")),
    ("breast", ("breast", "mammary", "lumpectomy", "mastectomy")),
    ("lymph_node", ("lymph node", "axillary node", "mediastinal node", "lymphadenopathy", "adenopathy", "node")),
    ("peritoneum", ("periton", "ascites")),
    ("urinary_bladder", ("urinary bladder", "bladder")),
    ("bone", ("bone", "osseous", "spine", "vertebr", "sacrum", "rib", "iliac", "femur")),
    ("brain", ("brain", "intracranial", "ich", "subdural", "epidural", "subarachnoid")),
    ("aorta", ("aorta", "aortic")),
)


def normalize_organ_compartment(text: str) -> str:
    """Normalize anatomical text into a canonical organ compartment slug."""
    tl = str(text or "").strip().lower()
    if not tl or tl == "unspecified":
        return "unspecified"
    for canonical, pats in _ORGAN_ALIASES:
        if any(p in tl for p in pats):
            return canonical
    cleaned = re.sub(r"[^a-z0-9]+", "_", tl).strip("_")
    return cleaned or "unspecified"


def normalize_laterality(text: str) -> str:
    """Infer canonical laterality (`left`, `right`, `bilateral`, `midline`, `unspecified`)."""
    tl = str(text or "").strip().lower()
    if "bilateral" in tl or ("left" in tl and "right" in tl):
        return "bilateral"
    if re.search(r"\bleft\b|\bl\.?\s+(?:lung|kidney|breast|lobe|hepatic|adrenal)\b", tl):
        return "left"
    if re.search(r"\bright\b|\br\.?\s+(?:lung|kidney|breast|lobe|hepatic|adrenal)\b", tl):
        return "right"
    if "midline" in tl or "central" in tl:
        return "midline"
    return "unspecified"


def normalize_finding_category(text: str) -> str:
    tl = str(text or "").strip().lower()
    if "cyst" in tl:
        return "cyst"
    if any(k in tl for k in ("calcif", "calculus", "calculi", "stone", "cholelith", "nephrolith")):
        return "calcification"
    if "nodule" in tl:
        return "nodule"
    if any(k in tl for k in ("mass", "tumor", "lesion", "metastas", "neoplasm", "carcinoma")):
        return "mass"
    if any(k in tl for k in ("effusion", "ascites", "fluid")):
        return "fluid"
    if any(k in tl for k in ("node", "lymphadenopathy", "adenopathy")):
        return "lymphadenopathy"
    if any(k in tl for k in ("hemorrhage", "hematoma", "bleed")):
        return "hemorrhage"
    if any(k in tl for k in ("sclerotic", "lytic", "fracture", "osseous")):
        return "bone_lesion"
    if any(k in tl for k in ("steatosis", "fatty")):
        return "steatosis"
    if "consolidation" in tl:
        return "consolidation"
    if any(k in tl for k in ("opacity", "ground-glass")):
        return "opacity"
    return re.sub(r"[^a-z0-9]+", "_", tl).strip("_") or "unspecified"


def check_symbolic_compatibility(
    a: FindingAttributeRecord,
    b: FindingAttributeRecord,
) -> Tuple[bool, Optional[str]]:
    """
    Hard Symbolic Compatibility Gate executed BEFORE any vector similarity math.
    Strictly forbids opposing laterality (`left` vs `right`), incompatible organ
    compartments, or opposing polarity (`present` vs `absent`).
    """
    lat_a = normalize_laterality(a.laterality)
    lat_b = normalize_laterality(b.laterality)
    if {lat_a, lat_b} == {"left", "right"}:
        return (False, "opposing_laterality_left_vs_right")

    org_a = normalize_organ_compartment(a.organ)
    org_b = normalize_organ_compartment(b.organ)
    if org_a != "unspecified" and org_b != "unspecified" and org_a != org_b:
        return (False, f"incompatible_organ_{org_a}_vs_{org_b}")

    if {a.polarity, b.polarity} == {"present", "absent"}:
        return (False, "opposing_polarity")

    return (True, None)


def _size_bucket(diam_mm: Optional[float]) -> str:
    if diam_mm is None:
        return "sz_unknown"
    d = float(diam_mm)
    if d < 6.0:
        return "sz_sub6"
    if d < 10.0:
        return "sz_6_10"
    if d < 20.0:
        return "sz_10_20"
    if d < 40.0:
        return "sz_20_40"
    return "sz_40plus"


def _add_hashed_slot(vec: List[float], slot_name: str, value: str, weight: float) -> None:
    txt = str(value or "").strip().lower()
    if not txt or txt == "unspecified":
        return
    dim = len(vec)
    tokens = [t for t in re.findall(r"[a-z0-9_]+", txt) if t] or [txt]
    for tok in tokens:
        key = f"{slot_name}={tok}".encode("utf-8")
        digest = hashlib.blake2b(key, digest_size=8).digest()
        h = int.from_bytes(digest, "little")
        idx = h % dim
        sign = 1.0 if ((h >> 63) & 1) == 0 else -1.0
        vec[idx] += sign * float(weight)


def _l2_normalize(vec: Sequence[float]) -> List[float]:
    norm = math.sqrt(sum(float(x) * float(x) for x in vec))
    if norm <= 1e-12:
        return [0.0 for _ in vec]
    return [float(x) / norm for x in vec]


def _cosine_sim(va: Sequence[float], vb: Sequence[float]) -> float:
    n = min(len(va), len(vb))
    if n == 0:
        return 0.0
    dot = sum(float(va[i]) * float(vb[i]) for i in range(n))
    na = math.sqrt(sum(float(va[i]) * float(va[i]) for i in range(n)))
    nb = math.sqrt(sum(float(vb[i]) * float(vb[i]) for i in range(n)))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return max(0.0, min(1.0, dot / (na * nb)))


class AttributeAwareFindingEmbedder:
    """
    Zero-download hashed-slot composite finding embedder with optional lazy-loaded local
    `sentence_transformers` encoder plug-in. Always enforces the Hard Symbolic Gate first.
    """

    def __init__(
        self,
        dim: int = 128,
        encoder_fn: Optional[Callable[[str], Sequence[float]]] = None,
        local_model_name: Optional[str] = None,
    ) -> None:
        self.dim = max(32, int(dim))
        self._encoder_fn = encoder_fn
        self.local_model_name = local_model_name
        self._lazy_model: Any = None
        self.backend_name = "custom_encoder" if encoder_fn is not None else "hashed_slot_fallback"

    def _lazy_load_encoder(self) -> Optional[Callable[[str], Sequence[float]]]:
        if self._encoder_fn is not None:
            return self._encoder_fn
        if not self.local_model_name:
            return None
        if self._lazy_model is None:
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore

                self._lazy_model = SentenceTransformer(self.local_model_name)
                self.backend_name = f"sentence_transformers:{self.local_model_name}"
            except Exception:
                return None
        return lambda s: self._lazy_model.encode(s, normalize_embeddings=True).tolist()

    def _record_to_text(self, rec: FindingAttributeRecord) -> str:
        return (
            f"organ:{normalize_organ_compartment(rec.organ)} "
            f"lat:{rec.laterality} "
            f"sub:{rec.subregion_lobe} "
            f"cat:{rec.finding_category} "
            f"morph:{rec.morphology_attenuation} "
            f"size:{_size_bucket(rec.max_diameter_mm)}"
        )

    def encode(self, rec: FindingAttributeRecord) -> List[float]:
        """Encode `FindingAttributeRecord` into a normalized composite float vector."""
        enc = self._lazy_load_encoder()
        if enc is not None:
            return _l2_normalize(list(enc(self._record_to_text(rec))))

        vec = [0.0] * self.dim
        _add_hashed_slot(vec, "cat", normalize_finding_category(rec.finding_category), weight=0.34)
        _add_hashed_slot(vec, "organ", normalize_organ_compartment(rec.organ), weight=0.32)
        _add_hashed_slot(vec, "lat", normalize_laterality(rec.laterality), weight=0.14)
        _add_hashed_slot(vec, "sub", rec.subregion_lobe, weight=0.10)
        _add_hashed_slot(vec, "morph", rec.morphology_attenuation, weight=0.06)
        _add_hashed_slot(vec, "size", _size_bucket(rec.max_diameter_mm), weight=0.04)
        return _l2_normalize(vec)

    def compute_similarity(
        self,
        a: FindingAttributeRecord,
        b: FindingAttributeRecord,
    ) -> Dict[str, Any]:
        """Apply Hard Symbolic Compatibility Gate first, then cosine similarity in `[0, 1]`."""
        compatible, block_reason = check_symbolic_compatibility(a, b)
        if not compatible:
            return {
                "compatible": False,
                "block_reason": block_reason,
                "similarity": 0.0,
                "backend": self.backend_name,
            }
        sim = _cosine_sim(self.encode(a), self.encode(b))
        cat_a = normalize_finding_category(a.finding_category)
        cat_b = normalize_finding_category(b.finding_category)
        if cat_a != "unspecified" and cat_b != "unspecified":
            if cat_a == cat_b:
                sim = min(1.0, sim + 0.06)
            else:
                sim = max(0.0, sim - 0.10)
        return {
            "compatible": True,
            "block_reason": None,
            "similarity": round(sim, 4),
            "backend": self.backend_name,
        }


def finding_dict_to_attribute_record(
    item: Dict[str, Any],
    source: str = "current_3d",
    study_date: Optional[str] = None,
) -> FindingAttributeRecord:
    """Normalize a canonical finding / CandidateFinding / Stage 4 dict into `FindingAttributeRecord`."""
    d = item.to_dict() if hasattr(item, "to_dict") else (dict(item) if isinstance(item, dict) else {})
    fname = str(d.get("finding_name") or d.get("finding_type") or d.get("finding") or "unspecified")
    loc = str(d.get("subregion_location") or d.get("anatomical_location") or d.get("subregion") or "")
    combined = f"{loc} {fname}"
    org = normalize_organ_compartment(combined)
    lat = normalize_laterality(combined)
    cat = normalize_finding_category(str(d.get("lesion_category") or fname))
    morph = str(d.get("attenuation_characterization") or "unspecified").strip().lower()
    if morph == "unspecified" and d.get("mean_hu") is not None:
        hu = float(d["mean_hu"])
        if hu < -100.0:
            morph = "ground_glass_or_subsolid"
        elif hu <= 25.0:
            morph = "hypodense_fluid"
        elif hu <= 120.0:
            morph = "soft_tissue"
        else:
            morph = "hyperdense_calcified"
    diam = (
        d.get("largest_diameter_mm")
        if d.get("largest_diameter_mm") is not None
        else d.get("max_3d_diameter_mm")
    )
    vol = d.get("total_volume_cc") if d.get("total_volume_cc") is not None else d.get("volume_cc")
    return FindingAttributeRecord(
        finding_id=str(d.get("finding_id") or f"{org}_{cat}"),
        organ=org,
        subregion_lobe=loc.strip().lower() or "unspecified",
        laterality=lat,
        finding_category=cat,
        morphology_attenuation=morph,
        max_diameter_mm=float(diam) if diam is not None else None,
        volume_cc=float(vol) if vol is not None else None,
        certainty_status=str(d.get("verifier_status") or d.get("certainty_status") or "INDETERMINATE"),
        polarity="present",
        study_date=study_date or (str(d["study_date"]) if d.get("study_date") is not None else None),
        source=str(source),
    )
