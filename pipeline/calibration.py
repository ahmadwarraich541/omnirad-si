"""
Versioned Cross-Fitted Per-Finding Confidence Calibration Engine (`pipeline/calibration.py`, v4.1 Sprint 4.5).

Pure-Python stdlib module (<50 KB RAM, 0 MB VRAM, <1 ms lookup latency) providing:
  - Stratified K-fold cross-fitting (`k_folds=5`, safely clamped to `min(k_folds, n_pos, n_neg)`)
    comparing `platt`, `temperature`, and `isotonic` (PAVA) by out-of-fold Brier score and
    10-bin Expected Calibration Error (ECE), auto-selecting the best calibrator per
    `(detector_name, finding_category)`.
  - Hard `min_positives=15` guard: classes below threshold remain explicitly `UNCALIBRATED`
    with zero fabricated probabilities or thresholds.
  - Monotonic out-of-fold B2B operating points:
      * `balanced_youden` (max `Sensitivity + Specificity - 1`)
      * `high_sensitivity_screening` (target `Sensitivity >= 0.95`)
      * `high_specificity_triage` (target `Specificity >= 0.95`)
    enforcing `high_sensitivity_screening <= balanced_youden <= high_specificity_triage`.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from pipeline.schemas import CalibratedConfidence


DEFAULT_CALIBRATION_ARTIFACT_PATH = (
    Path(__file__).resolve().parent.parent / "config" / "calibration" / "v4_default.json"
)

VALID_OPERATING_POINTS: Tuple[str, ...] = (
    "balanced_youden",
    "high_sensitivity_screening",
    "high_specificity_triage",
)


def _validate_operating_point(operating_point: Optional[str]) -> str:
    op = str(operating_point or "balanced_youden").strip().lower()
    if op not in VALID_OPERATING_POINTS:
        raise ValueError(
            f"Invalid operating_point '{operating_point}'. Valid options: {VALID_OPERATING_POINTS}"
        )
    return op


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _sigmoid(x: float) -> float:
    xc = _clamp(x, -40.0, 40.0)
    return 1.0 / (1.0 + math.exp(-xc))


def _logit(p: float) -> float:
    pc = _clamp(p, 1e-6, 1.0 - 1e-6)
    return math.log(pc / (1.0 - pc))


def _wilson_ci_95(p: float, n: int) -> Tuple[float, float]:
    """Compute Wilson 95% score confidence interval `(low, high)` bounded to `[0, 1]`."""
    if n <= 0:
        return (0.0, 1.0)
    z = 1.959963984540054
    z2 = z * z
    pc = _clamp(p, 0.0, 1.0)
    nf = float(n)
    denom = 1.0 + z2 / nf
    center = (pc + z2 / (2.0 * nf)) / denom
    half = (z * math.sqrt((pc * (1.0 - pc) + z2 / (4.0 * nf)) / nf)) / denom
    return (round(_clamp(center - half, 0.0, 1.0), 4), round(_clamp(center + half, 0.0, 1.0), 4))


def _norm_key(val: Optional[str]) -> str:
    return str(val or "*").strip().lower().replace(" ", "_") or "*"


def compute_brier_score(probs: Sequence[float], labels: Sequence[float]) -> float:
    """Compute mean squared probability error (Brier score; lower is better)."""
    n = len(probs)
    if n == 0 or n != len(labels):
        raise ValueError("probs and labels must be equal non-empty sequences.")
    return sum((_clamp(float(p), 0.0, 1.0) - float(y)) ** 2 for p, y in zip(probs, labels)) / float(n)


def compute_ece(probs: Sequence[float], labels: Sequence[float], n_bins: int = 10) -> float:
    """Compute equal-width Expected Calibration Error (ECE; lower is better)."""
    n = len(probs)
    if n == 0 or n != len(labels):
        raise ValueError("probs and labels must be equal non-empty sequences.")
    nb = max(2, int(n_bins))
    bins: List[List[Tuple[float, float]]] = [[] for _ in range(nb)]
    for p, y in zip(probs, labels):
        pc = _clamp(float(p), 0.0, 1.0)
        idx = min(nb - 1, int(pc * nb))
        bins[idx].append((pc, float(y)))
    ece = 0.0
    for b in bins:
        if not b:
            continue
        mean_p = sum(x[0] for x in b) / float(len(b))
        mean_y = sum(x[1] for x in b) / float(len(b))
        ece += (len(b) / float(n)) * abs(mean_p - mean_y)
    return ece


def _stratified_kfold_indices(
    scores: Sequence[float],
    labels: Sequence[float],
    k_folds: int = 5,
) -> List[List[int]]:
    """
    Deterministic stratified K-fold splitter interleaving score-sorted positives and
    negatives so every fold mirrors the overall class ratio and score range.
    """
    pos_idx = sorted([i for i, y in enumerate(labels) if float(y) >= 0.5], key=lambda i: float(scores[i]))
    neg_idx = sorted([i for i, y in enumerate(labels) if float(y) < 0.5], key=lambda i: float(scores[i]))
    eff_k = max(2, min(int(k_folds), len(pos_idx), len(neg_idx)))
    folds: List[List[int]] = [[] for _ in range(eff_k)]
    for k, i in enumerate(pos_idx):
        folds[k % eff_k].append(i)
    for k, i in enumerate(neg_idx):
        folds[k % eff_k].append(i)
    return folds


def _apply_isotonic(score: float, x_thresholds: Sequence[float], y_probabilities: Sequence[float]) -> float:
    if not x_thresholds or len(x_thresholds) != len(y_probabilities):
        raise ValueError("Isotonic table requires equal non-empty x_thresholds and y_probabilities.")
    xs = [float(x) for x in x_thresholds]
    ys = [_clamp(float(y), 0.0, 1.0) for y in y_probabilities]
    s = float(score)
    if s <= xs[0]:
        return ys[0]
    if s >= xs[-1]:
        return ys[-1]
    for i in range(len(xs) - 1):
        x0, x1 = xs[i], xs[i + 1]
        if x0 <= s <= x1:
            if abs(x1 - x0) < 1e-12:
                return ys[i + 1]
            frac = (s - x0) / (x1 - x0)
            return _clamp(ys[i] + frac * (ys[i + 1] - ys[i]), 0.0, 1.0)
    return ys[-1]


def _eval_calibrator_params(score: float, params: Dict[str, Any]) -> float:
    method = str(params.get("method") or "").strip().lower()
    if method == "platt":
        a = float(params["a"])
        b = float(params["b"])
        input_space = str(params.get("input_space") or "score").lower()
        x = _logit(score) if input_space == "logit" else float(score)
        return _clamp(_sigmoid(a * x + b), 0.0, 1.0)
    if method == "temperature":
        temp = max(float(params["temperature"]), 1e-4)
        return _clamp(_sigmoid(_logit(score) / temp), 0.0, 1.0)
    if method == "isotonic":
        return _apply_isotonic(score, params["x_thresholds"], params["y_probabilities"])
    raise ValueError(f"Unsupported calibration method '{method}'.")


def _fit_isotonic_pava(scores: Sequence[float], labels: Sequence[float]) -> Dict[str, Any]:
    """Exact pure-Python Pool-Adjacent-Violators Algorithm (PAVA) isotonic calibration."""
    pairs = sorted(zip(scores, labels), key=lambda t: t[0])
    blocks: List[List[float]] = []
    for x, y in pairs:
        blocks.append([float(y), 1.0, float(x), float(x)])
        while len(blocks) >= 2:
            m_prev = blocks[-2][0] / blocks[-2][1]
            m_curr = blocks[-1][0] / blocks[-1][1]
            if m_prev <= m_curr:
                break
            blocks[-2] = [
                blocks[-2][0] + blocks[-1][0],
                blocks[-2][1] + blocks[-1][1],
                blocks[-2][2],
                blocks[-1][3],
            ]
            blocks.pop()

    x_thresh: List[float] = []
    y_probs: List[float] = []
    for sum_y, cnt, _xmin, xmax in blocks:
        prob = _clamp(sum_y / cnt, 0.0, 1.0)
        if x_thresh and abs(xmax - x_thresh[-1]) < 1e-9:
            y_probs[-1] = round(prob, 5)
        else:
            x_thresh.append(round(xmax, 5))
            y_probs.append(round(prob, 5))
    return {
        "method": "isotonic",
        "x_thresholds": x_thresh,
        "y_probabilities": y_probs,
    }


def _fit_platt_scaling(scores: Sequence[float], labels: Sequence[float], l2: float = 0.05) -> Dict[str, Any]:
    """Damped L2-regularized gradient descent fitting `sigmoid(a * score + b)` in pure Python."""
    n = max(1, len(scores))
    xs = [float(x) for x in scores]
    ys = [float(y) for y in labels]
    a = 2.0
    b = -1.0
    lr = 0.5
    for _ in range(400):
        grad_a = 0.0
        grad_b = 0.0
        for x, y in zip(xs, ys):
            p = _sigmoid(a * x + b)
            err = p - y
            grad_a += err * x
            grad_b += err
        grad_a = grad_a / n + l2 * a
        grad_b = grad_b / n + l2 * b
        a -= lr * grad_a
        b -= lr * grad_b
        lr *= 0.996
    return {
        "method": "platt",
        "a": round(a, 5),
        "b": round(b, 5),
        "input_space": "score",
    }


def _fit_temperature_scaling(scores: Sequence[float], labels: Sequence[float]) -> Dict[str, Any]:
    """1D log-grid + golden-section search minimizing binary NLL over `T in [0.1, 10.0]`."""
    logits = [_logit(float(s)) for s in scores]
    ys = [float(y) for y in labels]

    def _nll(temp: float) -> float:
        t = max(temp, 1e-4)
        total = 0.0
        for lg, y in zip(logits, ys):
            p = _clamp(_sigmoid(lg / t), 1e-7, 1.0 - 1e-7)
            total -= y * math.log(p) + (1.0 - y) * math.log(1.0 - p)
        return total / max(1, len(ys))

    best_t = 1.0
    best_loss = _nll(1.0)
    for k in range(-20, 21):
        cand = 10.0 ** (k / 20.0)
        loss = _nll(cand)
        if loss < best_loss:
            best_loss = loss
            best_t = cand

    lo = max(0.1, best_t / 1.5)
    hi = min(10.0, best_t * 1.5)
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    for _ in range(30):
        if _nll(c) < _nll(d):
            hi = d
        else:
            lo = c
        c = hi - phi * (hi - lo)
        d = lo + phi * (hi - lo)
    opt_t = (lo + hi) / 2.0
    return {
        "method": "temperature",
        "temperature": round(opt_t, 5),
    }


def _fit_method(method: str, scores: Sequence[float], labels: Sequence[float]) -> Dict[str, Any]:
    if method == "isotonic":
        return _fit_isotonic_pava(scores, labels)
    if method == "platt":
        return _fit_platt_scaling(scores, labels)
    if method == "temperature":
        return _fit_temperature_scaling(scores, labels)
    raise ValueError(f"Unsupported calibration method '{method}'.")


def _metrics_at_threshold(
    probs: Sequence[float],
    labels: Sequence[float],
    thr: float,
) -> Dict[str, float]:
    n_pos = sum(1 for y in labels if float(y) >= 0.5)
    n_neg = sum(1 for y in labels if float(y) < 0.5)
    tp = sum(1 for p, y in zip(probs, labels) if float(p) >= thr and float(y) >= 0.5)
    tn = sum(1 for p, y in zip(probs, labels) if float(p) < thr and float(y) < 0.5)
    sens = float(tp) / float(n_pos) if n_pos > 0 else 0.0
    spec = float(tn) / float(n_neg) if n_neg > 0 else 0.0
    return {
        "threshold": round(_clamp(thr, 0.0, 1.0), 4),
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "youden_j": round(sens + spec - 1.0, 4),
    }


def compute_operating_points(
    oof_probs: Sequence[float],
    labels: Sequence[float],
    target_sensitivity: float = 0.95,
    target_specificity: float = 0.95,
) -> Dict[str, Dict[str, float]]:
    """
    Derive three monotonic operating points from out-of-fold calibrated probabilities:
      - `high_sensitivity_screening`: highest threshold with `sensitivity >= target_sensitivity`
      - `balanced_youden`: maximizes `J = sensitivity + specificity - 1`
      - `high_specificity_triage`: lowest threshold with `specificity >= target_specificity`
    Strictly guarantees `high_sensitivity_screening <= balanced_youden <= high_specificity_triage`.
    """
    uniq_sorted = sorted({_clamp(float(p), 0.0, 1.0) for p in oof_probs})
    grid = sorted({0.0, *uniq_sorted, 1.0})
    stats = [_metrics_at_threshold(oof_probs, labels, t) for t in grid]

    # Balanced Youden (tie-break toward higher specificity / middle threshold)
    best_youden = max(stats, key=lambda m: (m["youden_j"], m["specificity"], -abs(m["threshold"] - 0.5)))

    # High-sensitivity screening: highest threshold reaching target_sensitivity
    sens_cands = [m for m in stats if m["sensitivity"] >= float(target_sensitivity)]
    best_sens = max(sens_cands, key=lambda m: (m["threshold"], m["specificity"])) if sens_cands else stats[0]

    # High-specificity triage: lowest threshold reaching target_specificity
    spec_cands = [m for m in stats if m["specificity"] >= float(target_specificity)]
    best_spec = min(spec_cands, key=lambda m: (m["threshold"], -m["sensitivity"])) if spec_cands else stats[-1]

    # Enforce strict monotonic ordering across the three clinical operating points
    t_sens = min(best_sens["threshold"], best_youden["threshold"])
    t_spec = max(best_spec["threshold"], best_youden["threshold"])
    res_sens = best_sens if t_sens == best_sens["threshold"] else _metrics_at_threshold(oof_probs, labels, t_sens)
    res_youden = best_youden
    res_spec = best_spec if t_spec == best_spec["threshold"] else _metrics_at_threshold(oof_probs, labels, t_spec)

    return {
        "balanced_youden": res_youden,
        "high_sensitivity_screening": res_sens,
        "high_specificity_triage": res_spec,
    }


class CalibrationAdapter:
    """Versioned calibration table loader mapping raw detector scores to `CalibratedConfidence`."""

    def __init__(
        self,
        artifact_id: str = "v4_default_uncalibrated",
        status: str = "UNCALIBRATED",
        calibration_sample_n: int = 0,
        tables: Optional[Dict[str, Dict[str, Any]]] = None,
        operating_point: str = "balanced_youden",
        source_path: Optional[str] = None,
    ) -> None:
        self.artifact_id = str(artifact_id or "v4_default_uncalibrated")
        self.status = str(status or "UNCALIBRATED").upper()
        self.calibration_sample_n = max(0, int(calibration_sample_n))
        self.operating_point = _validate_operating_point(operating_point)
        self.tables: Dict[str, Dict[str, Any]] = {
            str(k).strip().lower(): dict(v)
            for k, v in (tables or {}).items()
            if isinstance(v, dict)
        }
        self.source_path = source_path

    @classmethod
    def from_dict(
        cls,
        payload: Dict[str, Any],
        operating_point: Optional[str] = None,
        source_path: Optional[str] = None,
    ) -> "CalibrationAdapter":
        if not isinstance(payload, dict):
            return cls(operating_point=operating_point or "balanced_youden")
        chosen_op = operating_point or str(payload.get("default_operating_point") or "balanced_youden")
        return cls(
            artifact_id=str(payload.get("artifact_id") or "v4_default_uncalibrated"),
            status=str(payload.get("status") or "UNCALIBRATED"),
            calibration_sample_n=int(payload.get("calibration_sample_n") or 0),
            tables=payload.get("tables") if isinstance(payload.get("tables"), dict) else {},
            operating_point=chosen_op,
            source_path=source_path,
        )

    @classmethod
    def from_json_path(
        cls,
        path: Optional[Union[str, Path]] = None,
        operating_point: Optional[str] = None,
    ) -> "CalibrationAdapter":
        target = Path(path) if path is not None else DEFAULT_CALIBRATION_ARTIFACT_PATH
        if not target.is_file():
            return cls(
                artifact_id="v4_default_uncalibrated",
                status="UNCALIBRATED",
                calibration_sample_n=0,
                tables={},
                operating_point=operating_point or "balanced_youden",
                source_path=None,
            )
        raw = json.loads(target.read_text(encoding="utf-8"))
        return cls.from_dict(raw, operating_point=operating_point, source_path=str(target))

    def _lookup_entry(self, detector_name: str, finding_category: str) -> Optional[Dict[str, Any]]:
        det = _norm_key(detector_name)
        cat = _norm_key(finding_category)
        for key in (f"{det}::{cat}", f"{det}::*", "*::*"):
            entry = self.tables.get(key)
            if isinstance(entry, dict):
                return entry
        return None

    def get_operating_point_info(
        self,
        detector_name: str,
        finding_category: str,
        operating_point: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Return the fitted operating-point metadata without fabricating thresholds when uncalibrated."""
        op = _validate_operating_point(operating_point or self.operating_point)
        entry = self._lookup_entry(detector_name, finding_category)
        if (
            entry is not None
            and str(entry.get("status") or "").upper() == "CALIBRATED"
            and int(entry.get("sample_n") or 0) > 0
        ):
            ops_map = entry.get("operating_points") or {}
            op_rec = ops_map.get(op)
            if isinstance(op_rec, dict) and op_rec.get("threshold") is not None:
                return {
                    "operating_point": op,
                    "threshold": float(op_rec["threshold"]),
                    "status": "CALIBRATED",
                    "sample_n": int(entry["sample_n"]),
                    "sensitivity": float(op_rec["sensitivity"]) if op_rec.get("sensitivity") is not None else None,
                    "specificity": float(op_rec["specificity"]) if op_rec.get("specificity") is not None else None,
                    "youden_j": float(op_rec["youden_j"]) if op_rec.get("youden_j") is not None else None,
                }
        return {
            "operating_point": op,
            "threshold": None,
            "status": "UNCALIBRATED",
            "sample_n": 0,
            "sensitivity": None,
            "specificity": None,
            "youden_j": None,
        }

    def calibrate(
        self,
        detector_name: str,
        finding_category: str,
        raw_score: Optional[float],
        is_deterministic_rule: bool = False,
    ) -> CalibratedConfidence:
        """Convert a raw detector/verifier score into a `CalibratedConfidence` (never fabricates probs)."""
        score_f: Optional[float] = None
        if raw_score is not None:
            try:
                val = float(raw_score)
                if math.isfinite(val):
                    score_f = val
            except (TypeError, ValueError):
                score_f = None

        if score_f is None and is_deterministic_rule:
            return CalibratedConfidence(
                raw_score=None,
                calibrated_probability=None,
                calibration_method="deterministic_hu_rule",
                calibration_artifact_id=self.artifact_id,
                calibration_sample_n=0,
                uncertainty_band=None,
                status="DETERMINISTIC_RULE",
            )

        entry = self._lookup_entry(detector_name, finding_category)
        if (
            score_f is not None
            and entry is not None
            and str(entry.get("status") or "").upper() == "CALIBRATED"
            and int(entry.get("sample_n") or 0) > 0
        ):
            method = str(entry.get("method") or "").strip().lower()
            sample_n = int(entry["sample_n"])
            try:
                prob = _eval_calibrator_params(score_f, entry)
                return CalibratedConfidence(
                    raw_score=round(score_f, 4),
                    calibrated_probability=round(prob, 4),
                    calibration_method=method,
                    calibration_artifact_id=self.artifact_id,
                    calibration_sample_n=sample_n,
                    uncertainty_band=_wilson_ci_95(prob, sample_n),
                    status="CALIBRATED",
                )
            except (KeyError, TypeError, ValueError):
                pass

        return CalibratedConfidence(
            raw_score=round(score_f, 4) if score_f is not None else None,
            calibrated_probability=None,
            calibration_method="uncalibrated_passthrough",
            calibration_artifact_id=self.artifact_id,
            calibration_sample_n=0,
            uncertainty_band=None,
            status="UNCALIBRATED",
        )

    def is_positive_at_operating_point(
        self,
        detector_name: str,
        finding_category: str,
        raw_score: Optional[float],
        default_uncalibrated_threshold: float = 0.5,
        operating_point: Optional[str] = None,
    ) -> Tuple[bool, CalibratedConfidence, Dict[str, Any]]:
        """
        Evaluate whether `raw_score` crosses the active operating-point threshold.
        Uses calibrated probability + OOF threshold when `CALIBRATED`; falls back transparently
        to `raw_score >= default_uncalibrated_threshold` when `UNCALIBRATED`.
        """
        cal = self.calibrate(detector_name, finding_category, raw_score)
        op_info = self.get_operating_point_info(detector_name, finding_category, operating_point=operating_point)
        if cal.status == "CALIBRATED" and cal.calibrated_probability is not None and op_info.get("threshold") is not None:
            thr = float(op_info["threshold"])
            return (
                bool(cal.calibrated_probability >= thr),
                cal,
                {**op_info, "threshold_used": thr, "threshold_source": "calibrated_oof"},
            )
        thr_fb = float(default_uncalibrated_threshold)
        is_pos = bool(cal.raw_score is not None and cal.raw_score >= thr_fb)
        return (
            is_pos,
            cal,
            {**op_info, "threshold_used": thr_fb, "threshold_source": "uncalibrated_default"},
        )


def format_calibrated_confidence_label(
    cal: Optional[Union[CalibratedConfidence, Dict[str, Any]]],
) -> str:
    """Format `CalibratedConfidence` cleanly for report tables and inline HTML provenance badges."""
    if cal is None:
        return "UNCALIBRATED (n=0)"
    d = cal.to_dict() if hasattr(cal, "to_dict") else (cal if isinstance(cal, dict) else {})
    status = str(d.get("status") or "UNCALIBRATED").upper()
    sample_n = int(d.get("calibration_sample_n") or 0)
    raw_s = d.get("raw_score")
    cal_p = d.get("calibrated_probability")

    if status == "DETERMINISTIC_RULE":
        return "DETERMINISTIC_RULE"
    if status == "CALIBRATED" and cal_p is not None and sample_n > 0:
        return f"CALIBRATED p={float(cal_p):.2f} (n={sample_n})"
    if raw_s is not None:
        return f"UNCALIBRATED (raw={float(raw_s):.2f}, n={sample_n})"
    return f"UNCALIBRATED (n={sample_n})"


def _cross_fit_method(
    method: str,
    scores: Sequence[float],
    labels: Sequence[float],
    folds: Sequence[Sequence[int]],
) -> Tuple[List[float], float, float]:
    n = len(scores)
    oof_probs = [0.5] * n
    all_idx = set(range(n))
    for val_idx in folds:
        val_set = set(val_idx)
        tr_idx = sorted(all_idx - val_set)
        tr_x = [scores[i] for i in tr_idx]
        tr_y = [labels[i] for i in tr_idx]
        params = _fit_method(method, tr_x, tr_y)
        for i in val_idx:
            oof_probs[i] = _eval_calibrator_params(scores[i], params)
    return oof_probs, compute_brier_score(oof_probs, labels), compute_ece(oof_probs, labels)


def fit_calibration_artifact(
    records: Sequence[Dict[str, Any]],
    method: str = "auto",
    artifact_id: str = "local_cohort_v4",
    min_samples: int = 5,
    min_positives: int = 15,
    k_folds: int = 5,
    target_sensitivity: float = 0.95,
    target_specificity: float = 0.95,
    output_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Fit a versioned cross-fitted calibration JSON artifact from labeled retrospective records:
      `{"detector_name": str, "finding_category": str, "raw_score": float, "label": 0|1}`.
    - Uses stratified K-fold cross-fitting (`eff_k = min(k_folds, n_pos, n_neg)`).
    - When `method="auto"`, evaluates `platt`, `temperature`, and `isotonic` (PAVA) out-of-fold
      and selects the lowest `(oof_brier, oof_ece)` calibrator per `(detector, category)`.
    - Enforces `min_positives=15` (configurable): classes below threshold stay `UNCALIBRATED`
      with zero fabricated thresholds.
    """
    meth = str(method or "auto").strip().lower()
    if meth not in {"auto", "isotonic", "platt", "temperature"}:
        raise ValueError(
            f"Unsupported calibration method '{method}'. Expected auto, isotonic, platt, or temperature."
        )

    grouped: Dict[str, List[Tuple[float, float]]] = {}
    for rec in records or ():
        if not isinstance(rec, dict) or rec.get("raw_score") is None or rec.get("label") is None:
            continue
        det = _norm_key(rec.get("detector_name"))
        cat = _norm_key(rec.get("finding_category"))
        key = f"{det}::{cat}"
        grouped.setdefault(key, []).append((float(rec["raw_score"]), 1.0 if bool(rec["label"]) else 0.0))

    tables: Dict[str, Dict[str, Any]] = {}
    total_calibrated_n = 0
    cand_methods = ("platt", "temperature", "isotonic") if meth == "auto" else (meth,)

    for key, pairs in sorted(grouped.items()):
        n = len(pairs)
        xs = [p[0] for p in pairs]
        ys = [p[1] for p in pairs]
        n_pos = sum(1 for y in ys if y >= 0.5)
        n_neg = n - n_pos

        if n < int(min_samples) or n_pos < int(min_positives) or n_neg < 2:
            if n < int(min_samples):
                reason = f"insufficient_samples ({n} < {int(min_samples)})"
            elif n_pos < int(min_positives):
                reason = f"insufficient_positives ({n_pos} < {int(min_positives)})"
            else:
                reason = f"insufficient_negatives ({n_neg} < 2)"
            tables[key] = {
                "status": "UNCALIBRATED",
                "method": "uncalibrated_passthrough",
                "sample_n": n,
                "positive_n": n_pos,
                "negative_n": n_neg,
                "operating_points": {},
                "reason": reason,
            }
            continue

        folds = _stratified_kfold_indices(xs, ys, k_folds=k_folds)
        eff_k = len(folds)
        candidate_metrics: Dict[str, Dict[str, float]] = {}
        best_choice: Optional[Tuple[float, float, str, List[float]]] = None

        for cm in cand_methods:
            oof_probs, brier, ece = _cross_fit_method(cm, xs, ys, folds)
            candidate_metrics[cm] = {
                "oof_brier": round(brier, 5),
                "oof_ece": round(ece, 5),
            }
            score_key = (brier, ece, cm, oof_probs)
            if best_choice is None or (brier, ece) < (best_choice[0], best_choice[1]):
                best_choice = score_key

        assert best_choice is not None
        best_brier, best_ece, chosen_method, chosen_oof_probs = best_choice
        full_params = _fit_method(chosen_method, xs, ys)
        op_points = compute_operating_points(
            chosen_oof_probs,
            ys,
            target_sensitivity=target_sensitivity,
            target_specificity=target_specificity,
        )

        tables[key] = {
            "status": "CALIBRATED",
            "sample_n": n,
            "positive_n": n_pos,
            "negative_n": n_neg,
            "selected_method": chosen_method,
            "oof_metrics": {
                "k_folds": eff_k,
                "oof_brier": round(best_brier, 5),
                "oof_ece": round(best_ece, 5),
                "candidates": candidate_metrics,
            },
            "operating_points": op_points,
            **full_params,
        }
        total_calibrated_n += n

    artifact = {
        "artifact_id": str(artifact_id),
        "schema_version": "4.1.0",
        "status": "CALIBRATED" if total_calibrated_n > 0 else "UNCALIBRATED",
        "calibration_sample_n": total_calibrated_n,
        "default_operating_point": "balanced_youden",
        "valid_operating_points": list(VALID_OPERATING_POINTS),
        "min_positives_required": int(min_positives),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "tables": tables,
    }
    if output_path is not None:
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    return artifact
