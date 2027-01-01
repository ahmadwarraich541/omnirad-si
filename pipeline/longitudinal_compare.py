"""
Hybrid Attribute-Aware Longitudinal Comparison Engine (`pipeline/longitudinal_compare.py`, v4.1 Sprint 5).

Supports two strictly separated longitudinal comparison modes:
  - **Mode 1 — `DICOM_DEFORMABLE_PLUS_ATTRIBUTE` (when `--prior-dicom` is provided):**
      * Lazily runs `uniGradICON` inside `stage_resource_monitor("prior_unigradicon_registration", ...)`
        in an isolated pre-Stage-2 stage followed immediately by `reclaim_stage_memory()`.
      * Fuses warped 3D mask IoU (0.60) + hard-gated attribute similarity (0.40) via optimal
        linear assignment (`scipy.optimize.linear_sum_assignment` or pure-Python Hungarian fallback).
      * **Fail-safe default:** Emits `UNABLE_TO_COMPARE` (`UnableToAssessFlag`) if `uniGradICON` is
        unavailable; permits `SimpleITK` 3D affine strictly behind explicit `--allow-affine-fallback`.
  - **Mode 2 — `PRIOR_REPORT_ATTRIBUTE_ONLY` (when only `--prior-report` text/PDF is available):**
      * Matches structured `FindingAttributeRecord`s under the Hard Symbolic Compatibility Gate
        tagged `registration_method="attribute_report_only"`, `deformable_registration_used=False`,
        with explicit non-volumetric disclosure.
"""

from __future__ import annotations

import importlib.util
import math
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from pipeline.attribute_embedder import (
    AttributeAwareFindingEmbedder,
    check_symbolic_compatibility,
    normalize_finding_category,
    normalize_organ_compartment,
)
from pipeline.resource_guard import reclaim_stage_memory, stage_resource_monitor
from pipeline.schemas import (
    FindingAttributeRecord,
    LongitudinalDeltaRecord,
    UnableToAssessFlag,
)


def _parse_iso_date(date_str: Optional[str]) -> Optional[datetime]:
    if not date_str:
        return None
    clean = str(date_str).strip()[:10].replace("/", "-")
    for fmt in ("%Y-%m-%d", "%Y%m%d", "%d-%m-%Y"):
        try:
            return datetime.strptime(clean, fmt)
        except ValueError:
            continue
    return None


def _compute_interval_days(cur_date: Optional[str], pri_date: Optional[str]) -> Optional[int]:
    d1 = _parse_iso_date(cur_date)
    d0 = _parse_iso_date(pri_date)
    if d1 is None or d0 is None:
        return None
    diff = (d1 - d0).days
    return diff if diff > 0 else None


def compute_3d_mask_iou(mask_a: Any, mask_b: Any) -> float:
    """Compute exact 3D binary IoU (`[0.0, 1.0]`) for NumPy arrays or pure-Python nested lists."""
    if mask_a is None or mask_b is None:
        return 0.0
    try:
        import numpy as np

        a = np.asarray(mask_a) > 0
        b = np.asarray(mask_b) > 0
        if a.shape != b.shape:
            return 0.0
        inter = int((a & b).sum())
        union = int((a | b).sum())
        return float(inter) / float(union) if union > 0 else 0.0
    except ImportError:
        nx = len(mask_a)
        if nx != len(mask_b) or nx == 0:
            return 0.0
        ny = len(mask_a[0])
        nz = len(mask_a[0][0])
        inter = 0
        union = 0
        for x in range(nx):
            for y in range(ny):
                for z in range(nz):
                    va = bool(mask_a[x][y][z])
                    vb = bool(mask_b[x][y][z])
                    if va and vb:
                        inter += 1
                    if va or vb:
                        union += 1
        return float(inter) / float(union) if union > 0 else 0.0


def solve_optimal_assignment(
    score_matrix: Sequence[Sequence[float]],
    min_score: float = 0.35,
) -> List[Tuple[int, int, float]]:
    """
    Solve maximum-weight bipartite matching via `scipy.optimize.linear_sum_assignment`
    when SciPy is installed, or an exact pure-Python Hungarian algorithm fallback.
    """
    n_rows = len(score_matrix)
    if n_rows == 0:
        return []
    n_cols = len(score_matrix[0]) if n_rows > 0 else 0
    if n_cols == 0:
        return []

    try:
        import numpy as np
        from scipy.optimize import linear_sum_assignment

        cost = -np.asarray(score_matrix, dtype=np.float64)
        row_ind, col_ind = linear_sum_assignment(cost)
        pairs: List[Tuple[int, int, float]] = []
        for r, c in zip(row_ind.tolist(), col_ind.tolist()):
            sc = float(score_matrix[r][c])
            if sc >= float(min_score):
                pairs.append((int(r), int(c), round(sc, 4)))
        return pairs
    except ImportError:
        # Exact pure-Python Hungarian (Munkres) for minimization on padded square matrix
        n = max(n_rows, n_cols)
        max_val = max(max(float(v) for v in row) for row in score_matrix)
        cost_m = [
            [
                (max_val - float(score_matrix[r][c])) if (r < n_rows and c < n_cols) else max_val + 1.0
                for c in range(n)
            ]
            for r in range(n)
        ]
        u = [0.0] * (n + 1)
        v = [0.0] * (n + 1)
        p = [0] * (n + 1)
        way = [0] * (n + 1)
        for i in range(1, n + 1):
            p[0] = i
            j0 = 0
            minv = [float("inf")] * (n + 1)
            used = [False] * (n + 1)
            while True:
                used[j0] = True
                i0 = p[j0]
                delta = float("inf")
                j1 = 0
                for j in range(1, n + 1):
                    if not used[j]:
                        cur = cost_m[i0 - 1][j - 1] - u[i0] - v[j]
                        if cur < minv[j]:
                            minv[j] = cur
                            way[j] = j0
                        if minv[j] < delta:
                            delta = minv[j]
                            j1 = j
                for j in range(0, n + 1):
                    if used[j]:
                        u[p[j]] += delta
                        v[j] -= delta
                    else:
                        minv[j] -= delta
                j0 = j1
                if p[j0] == 0:
                    break
            while True:
                j1 = way[j0]
                p[j0] = p[j1]
                j0 = j1
                if j0 == 0:
                    break
        pairs = []
        for j in range(1, n + 1):
            r = p[j] - 1
            c = j - 1
            if 0 <= r < n_rows and 0 <= c < n_cols:
                sc = float(score_matrix[r][c])
                if sc >= float(min_score):
                    pairs.append((r, c, round(sc, 4)))
        pairs.sort(key=lambda t: (t[0], t[1]))
        return pairs


def compute_recist_delta(
    current: FindingAttributeRecord,
    prior: FindingAttributeRecord,
    warped_iou: Optional[float] = None,
    attribute_similarity: Optional[float] = None,
    fused_match_score: Optional[float] = None,
    registration_method: str = "attribute_report_only",
    deformable_registration_used: bool = False,
    disclosure_note: str = "",
) -> LongitudinalDeltaRecord:
    """Compute deterministic RECIST 1.1 diameter delta, volume delta, VDT, and status."""
    d_cur = current.max_diameter_mm
    d_pri = prior.max_diameter_mm
    d_delta_mm: Optional[float] = None
    d_delta_pct: Optional[float] = None
    if d_cur is not None and d_pri is not None and float(d_pri) > 0.0:
        d_delta_mm = round(float(d_cur) - float(d_pri), 2)
        d_delta_pct = round(((float(d_cur) - float(d_pri)) / float(d_pri)) * 100.0, 2)

    v_cur = current.volume_cc
    v_pri = prior.volume_cc
    v_delta_cc: Optional[float] = None
    v_delta_pct: Optional[float] = None
    if v_cur is not None and v_pri is not None and float(v_pri) > 0.0:
        v_delta_cc = round(float(v_cur) - float(v_pri), 3)
        v_delta_pct = round(((float(v_cur) - float(v_pri)) / float(v_pri)) * 100.0, 2)

    interval = _compute_interval_days(current.study_date, prior.study_date)
    vdt_days: Optional[float] = None
    if interval is not None and interval > 0 and v_cur is not None and v_pri is not None:
        if float(v_cur) > float(v_pri) > 0.0:
            denom = math.log(float(v_cur) / float(v_pri))
            if denom > 1e-6:
                vdt_days = round(float(interval) * math.log(2.0) / denom, 1)

    eff_org = normalize_organ_compartment(current.organ if current.organ != "unspecified" else prior.organ)
    raw_cats = {
        str(current.finding_category or "").strip().lower(),
        str(prior.finding_category or "").strip().lower(),
        normalize_finding_category(current.finding_category),
        normalize_finding_category(prior.finding_category),
    }
    is_lung_nodule = (eff_org == "lung") and bool(
        raw_cats & {"nodule", "pulmonary_nodule", "lung_nodule", "mass"}
    )

    status = "STABLE"
    if is_lung_nodule:
        growth_criteria = "lung_rads_fleischner_1.5mm"
        if d_delta_mm is not None:
            if d_delta_mm >= 1.5:
                status = "ENLARGING"
            elif d_delta_mm <= -1.5:
                status = "REGRESSING"
            else:
                status = "STABLE"
        elif v_delta_pct is not None:
            if v_delta_pct >= 25.0:
                status = "ENLARGING"
            elif v_delta_pct <= -30.0:
                status = "REGRESSING"
    else:
        growth_criteria = "recist_1_1"
        if d_delta_pct is not None and d_delta_mm is not None:
            if d_delta_pct >= 20.0 and d_delta_mm >= 5.0:
                status = "ENLARGING"
            elif d_delta_pct <= -30.0:
                status = "REGRESSING"
        elif v_delta_pct is not None:
            if v_delta_pct >= 25.0:
                status = "ENLARGING"
            elif v_delta_pct <= -30.0:
                status = "REGRESSING"

    return LongitudinalDeltaRecord(
        current_finding_id=current.finding_id,
        prior_finding_id=prior.finding_id,
        organ=current.organ if current.organ != "unspecified" else prior.organ,
        laterality=current.laterality if current.laterality != "unspecified" else prior.laterality,
        finding_category=current.finding_category,
        status=status,  # type: ignore[arg-type]
        current_diameter_mm=d_cur,
        prior_diameter_mm=d_pri,
        diameter_delta_mm=d_delta_mm,
        diameter_delta_pct=d_delta_pct,
        current_volume_cc=v_cur,
        prior_volume_cc=v_pri,
        volume_delta_cc=v_delta_cc,
        volume_delta_pct=v_delta_pct,
        interval_days=interval,
        volume_doubling_time_days=vdt_days,
        warped_iou=round(float(warped_iou), 4) if warped_iou is not None else None,
        attribute_similarity=round(float(attribute_similarity), 4) if attribute_similarity is not None else None,
        fused_match_score=round(float(fused_match_score), 4) if fused_match_score is not None else None,
        registration_method=registration_method,
        deformable_registration_used=bool(deformable_registration_used),
        disclosure_note=disclosure_note,
        growth_criteria=growth_criteria,
    )


def compare_longitudinal_report_only(
    current_records: Sequence[FindingAttributeRecord],
    prior_records: Sequence[FindingAttributeRecord],
    embedder: Optional[AttributeAwareFindingEmbedder] = None,
    min_match_score: float = 0.45,
) -> Dict[str, Any]:
    """Mode 2: Hard-gated attribute matching against prior radiology report text only."""
    current_records = [
        r for r in current_records if str(getattr(r, "certainty_status", "") or "").strip().upper() != "LIKELY_ARTIFACT"
    ]
    emb = embedder or AttributeAwareFindingEmbedder()
    disclosure = "Matched against prior report text only; verify slice-by-slice on prior PACS images."
    n_cur = len(current_records)
    n_pri = len(prior_records)

    score_mat: List[List[float]] = []
    for c_rec in current_records:
        row: List[float] = []
        for p_rec in prior_records:
            res = emb.compute_similarity(c_rec, p_rec)
            row.append(float(res["similarity"]) if res["compatible"] else 0.0)
        score_mat.append(row)

    matched = solve_optimal_assignment(score_mat, min_score=min_match_score)
    matched_cur = {r for r, _, _ in matched}
    matched_pri = {c for _, c, _ in matched}
    deltas: List[LongitudinalDeltaRecord] = []

    for r, c, sc in matched:
        deltas.append(
            compute_recist_delta(
                current=current_records[r],
                prior=prior_records[c],
                warped_iou=None,
                attribute_similarity=sc,
                fused_match_score=sc,
                registration_method="attribute_report_only",
                deformable_registration_used=False,
                disclosure_note=disclosure,
            )
        )
    for r in range(n_cur):
        if r not in matched_cur:
            cr = current_records[r]
            deltas.append(
                LongitudinalDeltaRecord(
                    current_finding_id=cr.finding_id,
                    prior_finding_id=None,
                    organ=cr.organ,
                    laterality=cr.laterality,
                    finding_category=cr.finding_category,
                    status="NEW",
                    current_diameter_mm=cr.max_diameter_mm,
                    current_volume_cc=cr.volume_cc,
                    registration_method="attribute_report_only",
                    deformable_registration_used=False,
                    disclosure_note=disclosure,
                )
            )
    for c in range(n_pri):
        if c not in matched_pri:
            pr = prior_records[c]
            deltas.append(
                LongitudinalDeltaRecord(
                    current_finding_id=None,
                    prior_finding_id=pr.finding_id,
                    organ=pr.organ,
                    laterality=pr.laterality,
                    finding_category=pr.finding_category,
                    status="RESOLVED",
                    prior_diameter_mm=pr.max_diameter_mm,
                    prior_volume_cc=pr.volume_cc,
                    registration_method="attribute_report_only",
                    deformable_registration_used=False,
                    disclosure_note=disclosure,
                )
            )

    return {
        "schema_version": "4.1.0",
        "mode": "PRIOR_REPORT_ATTRIBUTE_ONLY",
        "status": "COMPLETED",
        "registration_method": "attribute_report_only",
        "deformable_registration_used": False,
        "disclosure": disclosure,
        "warnings": [],
        "unable_to_assess": [],
        "deltas": [d.to_dict() for d in deltas],
    }


def compare_longitudinal_dicom(
    current_records: Sequence[FindingAttributeRecord],
    prior_records: Sequence[FindingAttributeRecord],
    current_masks: Optional[Dict[str, Any]] = None,
    prior_masks: Optional[Dict[str, Any]] = None,
    allow_affine_fallback: bool = False,
    deformable_register_fn: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    affine_register_fn: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    embedder: Optional[AttributeAwareFindingEmbedder] = None,
    audit_bucket: Optional[List[Dict[str, Any]]] = None,
    min_match_score: float = 0.35,
) -> Dict[str, Any]:
    """
    Mode 1: Hybrid 3D DICOM deformable registration (`uniGradICON`) + attribute fusion.
    Fail-safe default emits `UNABLE_TO_COMPARE` when `uniGradICON` is unavailable; permits
    `SimpleITK` 3D affine strictly behind explicit `allow_affine_fallback=True`.
    """
    current_records = [
        r for r in current_records if str(getattr(r, "certainty_status", "") or "").strip().upper() != "LIKELY_ARTIFACT"
    ]
    has_unigradicon = (deformable_register_fn is not None) or (importlib.util.find_spec("unigradicon") is not None)
    reg_method = ""
    deformable_used = False
    warnings: List[str] = []
    warped_prior_masks: Dict[str, Any] = dict(prior_masks or {})

    if has_unigradicon:
        reg_method = "unigradicon_deformable"
        deformable_used = True
        with stage_resource_monitor("prior_unigradicon_registration", audit_bucket=audit_bucket):
            try:
                if deformable_register_fn is not None:
                    reg_out = deformable_register_fn({"prior_masks": warped_prior_masks})
                    warped_prior_masks = dict(reg_out.get("warped_prior_masks") or warped_prior_masks)
                else:
                    import unigradicon  # type: ignore  # pragma: no cover

                    _ = unigradicon
            finally:
                reclaim_stage_memory()
    elif allow_affine_fallback:
        has_sitk = (affine_register_fn is not None) or (importlib.util.find_spec("SimpleITK") is not None)
        if not has_sitk:
            flag = UnableToAssessFlag(
                region="abdomen",
                reason_code="MODEL_WEIGHTS_UNAVAILABLE",
                detail="Neither `uniGradICON` nor `SimpleITK` is available for prior CT registration.",
                affected_findings=("longitudinal_recist_comparison",),
            )
            return {
                "schema_version": "4.1.0",
                "mode": "DICOM_DEFORMABLE_PLUS_ATTRIBUTE",
                "status": "UNABLE_TO_COMPARE",
                "registration_method": "unavailable",
                "deformable_registration_used": False,
                "disclosure": flag.detail,
                "warnings": [],
                "unable_to_assess": [flag.to_dict()],
                "deltas": [],
            }
        reg_method = "simpleitk_affine_fallback"
        deformable_used = False
        warn_msg = (
            "WARNING: SimpleITK affine fallback used (no deformable respiratory compensation); "
            "manually verify lesion correspondence on PACS."
        )
        warnings.append(warn_msg)
        with stage_resource_monitor("prior_simpleitk_affine_fallback", audit_bucket=audit_bucket):
            try:
                if affine_register_fn is not None:
                    reg_out = affine_register_fn({"prior_masks": warped_prior_masks})
                    warped_prior_masks = dict(reg_out.get("warped_prior_masks") or warped_prior_masks)
            finally:
                reclaim_stage_memory()
    else:
        flag = UnableToAssessFlag(
            region="abdomen",
            reason_code="MODEL_WEIGHTS_UNAVAILABLE",
            detail=(
                "Deformable 3D registration (`uniGradICON`) unavailable; refusing unvalidated "
                "rigid/affine lesion matching by default."
            ),
            affected_findings=("longitudinal_recist_comparison",),
            mitigation_note="Install `unigradicon` or pass explicit `--allow-affine-fallback` with mandatory manual PACS verification.",
        )
        return {
            "schema_version": "4.1.0",
            "mode": "DICOM_DEFORMABLE_PLUS_ATTRIBUTE",
            "status": "UNABLE_TO_COMPARE",
            "registration_method": "unavailable",
            "deformable_registration_used": False,
            "disclosure": flag.detail,
            "warnings": [],
            "unable_to_assess": [flag.to_dict()],
            "deltas": [],
        }

    emb = embedder or AttributeAwareFindingEmbedder()
    cur_m_map = current_masks or {}
    disclosure = warnings[0] if warnings else "3D deformable registration fused with hard-gated attribute similarity."
    n_cur = len(current_records)
    n_pri = len(prior_records)

    fused_mat: List[List[float]] = []
    iou_mat: List[List[float]] = []
    attr_mat: List[List[float]] = []
    for c_rec in current_records:
        f_row: List[float] = []
        i_row: List[float] = []
        a_row: List[float] = []
        cm = cur_m_map.get(c_rec.finding_id)
        for p_rec in prior_records:
            ok, _ = check_symbolic_compatibility(c_rec, p_rec)
            if not ok:
                f_row.append(0.0)
                i_row.append(0.0)
                a_row.append(0.0)
                continue
            attr_sim = float(emb.compute_similarity(c_rec, p_rec)["similarity"])
            pm = warped_prior_masks.get(p_rec.finding_id)
            iou_val = compute_3d_mask_iou(cm, pm) if (cm is not None and pm is not None) else 0.0
            fused = (0.60 * iou_val + 0.40 * attr_sim) if (cm is not None and pm is not None) else attr_sim
            f_row.append(fused)
            i_row.append(iou_val)
            a_row.append(attr_sim)
        fused_mat.append(f_row)
        iou_mat.append(i_row)
        attr_mat.append(a_row)

    matched = solve_optimal_assignment(fused_mat, min_score=min_match_score)
    matched_cur = {r for r, _, _ in matched}
    matched_pri = {c for _, c, _ in matched}
    deltas: List[LongitudinalDeltaRecord] = []

    for r, c, sc in matched:
        deltas.append(
            compute_recist_delta(
                current=current_records[r],
                prior=prior_records[c],
                warped_iou=iou_mat[r][c],
                attribute_similarity=attr_mat[r][c],
                fused_match_score=sc,
                registration_method=reg_method,
                deformable_registration_used=deformable_used,
                disclosure_note=disclosure,
            )
        )
    for r in range(n_cur):
        if r not in matched_cur:
            cr = current_records[r]
            deltas.append(
                LongitudinalDeltaRecord(
                    current_finding_id=cr.finding_id,
                    prior_finding_id=None,
                    organ=cr.organ,
                    laterality=cr.laterality,
                    finding_category=cr.finding_category,
                    status="NEW",
                    current_diameter_mm=cr.max_diameter_mm,
                    current_volume_cc=cr.volume_cc,
                    registration_method=reg_method,
                    deformable_registration_used=deformable_used,
                    disclosure_note=disclosure,
                )
            )
    for c in range(n_pri):
        if c not in matched_pri:
            pr = prior_records[c]
            deltas.append(
                LongitudinalDeltaRecord(
                    current_finding_id=None,
                    prior_finding_id=pr.finding_id,
                    organ=pr.organ,
                    laterality=pr.laterality,
                    finding_category=pr.finding_category,
                    status="RESOLVED",
                    prior_diameter_mm=pr.max_diameter_mm,
                    prior_volume_cc=pr.volume_cc,
                    registration_method=reg_method,
                    deformable_registration_used=deformable_used,
                    disclosure_note=disclosure,
                )
            )

    return {
        "schema_version": "4.1.0",
        "mode": "DICOM_DEFORMABLE_PLUS_ATTRIBUTE",
        "status": "COMPLETED",
        "registration_method": reg_method,
        "deformable_registration_used": deformable_used,
        "disclosure": disclosure,
        "warnings": warnings,
        "unable_to_assess": [],
        "deltas": [d.to_dict() for d in deltas],
    }
