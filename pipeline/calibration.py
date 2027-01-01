"""
Versioned Per-Finding Confidence Calibration Engine (`pipeline/calibration.py`, v4.0 Sprint 4).

Pure-Python stdlib module replacing pseudo-probabilistic model-agreement tier labels with
explicitly versioned per-finding confidence records (`CalibratedConfidence`):
  - Supports `platt`, `temperature`, and `isotonic` calibration tables keyed by
    `(detector_name, finding_category)`.
  - Ships `config/calibration/v4_default.json` explicitly as `status="UNCALIBRATED"`,
    `calibration_sample_n=0` (raw score passthrough, zero fabricated probabilities).
  - Provides `fit_calibration_artifact(...)` for Wave 2 local retrospective cohorts
    (exact pure-Python PAVA isotonic regression, damped L2-regularized Platt scaling,
    and golden-section temperature scaling).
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


class CalibrationAdapter:
    """Versioned calibration table loader mapping raw detector scores to `CalibratedConfidence`."""

    def __init__(
        self,
        artifact_id: str = "v4_default_uncalibrated",
        status: str = "UNCALIBRATED",
        calibration_sample_n: int = 0,
        tables: Optional[Dict[str, Dict[str, Any]]] = None,
        source_path: Optional[str] = None,
    ) -> None:
        self.artifact_id = str(artifact_id or "v4_default_uncalibrated")
        self.status = str(status or "UNCALIBRATED").upper()
        self.calibration_sample_n = max(0, int(calibration_sample_n))
        self.tables: Dict[str, Dict[str, Any]] = {
            str(k).strip().lower(): dict(v)
            for k, v in (tables or {}).items()
            if isinstance(v, dict)
        }
        self.source_path = source_path

    @classmethod
    def from_dict(cls, payload: Dict[str, Any], source_path: Optional[str] = None) -> "CalibrationAdapter":
        if not isinstance(payload, dict):
            return cls()
        return cls(
            artifact_id=str(payload.get("artifact_id") or "v4_default_uncalibrated"),
            status=str(payload.get("status") or "UNCALIBRATED"),
            calibration_sample_n=int(payload.get("calibration_sample_n") or 0),
            tables=payload.get("tables") if isinstance(payload.get("tables"), dict) else {},
            source_path=source_path,
        )

    @classmethod
    def from_json_path(cls, path: Optional[Union[str, Path]] = None) -> "CalibrationAdapter":
        target = Path(path) if path is not None else DEFAULT_CALIBRATION_ARTIFACT_PATH
        if not target.is_file():
            return cls(
                artifact_id="v4_default_uncalibrated",
                status="UNCALIBRATED",
                calibration_sample_n=0,
                tables={},
                source_path=None,
            )
        raw = json.loads(target.read_text(encoding="utf-8"))
        return cls.from_dict(raw, source_path=str(target))

    def _lookup_entry(self, detector_name: str, finding_category: str) -> Optional[Dict[str, Any]]:
        det = _norm_key(detector_name)
        cat = _norm_key(finding_category)
        for key in (f"{det}::{cat}", f"{det}::*", "*::*"):
            entry = self.tables.get(key)
            if isinstance(entry, dict):
                return entry
        return None

    def calibrate(
        self,
        detector_name: str,
        finding_category: str,
        raw_score: Optional[float],
        is_deterministic_rule: bool = False,
    ) -> CalibratedConfidence:
        """
        Convert a raw detector/verifier score into a `CalibratedConfidence`.
        Never fabricates probabilities when no fitted local cohort table exists (`n == 0`).
        """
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
                if method == "platt":
                    a = float(entry["a"])
                    b = float(entry["b"])
                    input_space = str(entry.get("input_space") or "score").lower()
                    x = _logit(score_f) if input_space == "logit" else score_f
                    prob = _sigmoid(a * x + b)
                elif method == "temperature":
                    temp = max(float(entry["temperature"]), 1e-4)
                    prob = _sigmoid(_logit(score_f) / temp)
                elif method == "isotonic":
                    prob = _apply_isotonic(score_f, entry["x_thresholds"], entry["y_probabilities"])
                else:
                    raise ValueError(f"Unsupported calibration method '{method}'.")

                prob = _clamp(prob, 0.0, 1.0)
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


def _fit_isotonic_pava(scores: Sequence[float], labels: Sequence[float]) -> Dict[str, Any]:
    """Exact pure-Python Pool-Adjacent-Violators Algorithm (PAVA) isotonic calibration."""
    pairs = sorted(zip(scores, labels), key=lambda t: t[0])
    # Each block: [sum_y, count, min_x, max_x]
    blocks: List[List[float]] = []
    for x, y in pairs:
        blocks.append([float(y), 1.0, float(x), float(x)])
        while len(blocks) >= 2:
            m_prev = blocks[-2][0] / blocks[-2][1]
            m_curr = blocks[-1][0] / blocks[-1][1]
            if m_prev <= m_curr:
                break
            merged = [
                blocks[-2][0] + blocks[-1][0],
                blocks[-2][1] + blocks[-1][1],
                blocks[-2][2],
                blocks[-1][3],
            ]
            blocks[-2] = merged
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

    # Coarse log-grid
    best_t = 1.0
    best_loss = _nll(1.0)
    for k in range(-20, 21):
        cand = 10.0 ** (k / 20.0)
        loss = _nll(cand)
        if loss < best_loss:
            best_loss = loss
            best_t = cand

    # Golden-section refinement around best_t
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


def fit_calibration_artifact(
    records: Sequence[Dict[str, Any]],
    method: str = "isotonic",
    artifact_id: str = "local_cohort_v4",
    min_samples: int = 5,
    output_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Fit a versioned calibration JSON artifact from labeled retrospective records:
      `{"detector_name": str, "finding_category": str, "raw_score": float, "label": 0|1}`.
    Groups with fewer than `min_samples` stay explicitly `UNCALIBRATED`.
    """
    meth = str(method or "isotonic").strip().lower()
    if meth not in {"isotonic", "platt", "temperature"}:
        raise ValueError(f"Unsupported calibration method '{method}'. Expected isotonic, platt, or temperature.")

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
    for key, pairs in sorted(grouped.items()):
        n = len(pairs)
        if n < int(min_samples):
            tables[key] = {
                "status": "UNCALIBRATED",
                "method": "uncalibrated_passthrough",
                "sample_n": n,
                "reason": f"insufficient_samples ({n} < {int(min_samples)})",
            }
            continue
        xs = [p[0] for p in pairs]
        ys = [p[1] for p in pairs]
        if meth == "isotonic":
            params = _fit_isotonic_pava(xs, ys)
        elif meth == "platt":
            params = _fit_platt_scaling(xs, ys)
        else:
            params = _fit_temperature_scaling(xs, ys)
        tables[key] = {
            "status": "CALIBRATED",
            "sample_n": n,
            **params,
        }
        total_calibrated_n += n

    artifact = {
        "artifact_id": str(artifact_id),
        "schema_version": "4.0.0",
        "status": "CALIBRATED" if total_calibrated_n > 0 else "UNCALIBRATED",
        "calibration_sample_n": total_calibrated_n,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "tables": tables,
    }
    if output_path is not None:
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    return artifact
