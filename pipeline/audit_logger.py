"""
QMS Change Control, Immutable Audit Trail & Active Learning Data Engine (`pipeline/audit_logger.py`, v3.1).

Supports DRAP / SFDA SaMD QMS traceability:
  - Appends immutable JSONL records to `data/audit/qms_audit_log.jsonl`
  - Indexes runs & MONAI Label radiologist edits in SQLite `data/audit/qms_registry.db`
  - Computes deterministic model weight SHA-256 manifests (`compute_model_checksum`)
  - Logs MONAI Label radiologist mask edits + Dice deltas and queues corrected image/mask
    pairs into `data/training_queue/nnunet_raw/` for controlled nnU-Net v2 retraining.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import shutil
import sqlite3
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


def compute_model_checksum(path: Optional[str | Path], max_full_hash_bytes: int = 10 * 1024 * 1024) -> str:
    """
    Compute a deterministic, reproducible SHA-256 checksum for a weight file or model directory.
    Full-hashes files <= 10 MB; for huge multi-GB shards computes a deterministic digest over
    file paths, byte sizes, and first/last 64 KB chunks so verification stays fast on Drive/Colab.
    """
    if path is None:
        return "UNSPECIFIED"
    p = Path(path)
    if not p.exists():
        return "MISSING"

    h = hashlib.sha256()
    if p.is_file():
        sz = p.stat().st_size
        h.update(f"{p.name}:{sz}:".encode("utf-8"))
        with p.open("rb") as f:
            if sz <= max_full_hash_bytes:
                for chunk in iter(lambda: f.read(65536), b""):
                    h.update(chunk)
            else:
                h.update(f.read(65536))
                f.seek(max(0, sz - 65536))
                h.update(f.read(65536))
        return h.hexdigest()

    for child in sorted(c for c in p.rglob("*") if c.is_file()):
        rel = str(child.relative_to(p)).replace("\\", "/")
        sz = child.stat().st_size
        h.update(f"{rel}:{sz}:".encode("utf-8"))
        with child.open("rb") as f:
            if sz <= 262144:
                h.update(f.read())
            else:
                h.update(f.read(65536))
                f.seek(max(0, sz - 65536))
                h.update(f.read(65536))
    return h.hexdigest()


def _detect_git_commit(repo_root: Optional[Path] = None) -> str:
    root = repo_root or Path(__file__).resolve().parent.parent
    if not (root / ".git").exists():
        return "no_git_repo"
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=3.0,
        )
        return res.stdout.strip() if res.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def _anonymize_uid(raw_uid: Optional[str]) -> str:
    if not raw_uid:
        return "anon_unspecified"
    digest = hashlib.sha256(str(raw_uid).encode("utf-8")).hexdigest()[:16]
    return f"anon_{digest}"


@dataclass(frozen=True)
class ModelProvenanceRecord:
    name: str
    version: str
    weight_sha256: str


class QMSAuditLogger:
    """Immutable QMS audit log writer (JSONL + SQLite) & MONAI Label active-learning queue."""

    def __init__(
        self,
        audit_dir: str | Path = "data/audit",
        training_queue_dir: str | Path = "data/training_queue/nnunet_raw",
    ) -> None:
        self.audit_dir = Path(audit_dir).expanduser().resolve()
        self.training_queue_dir = Path(training_queue_dir).expanduser().resolve()
        self.audit_dir.mkdir(parents=True, exist_ok=True)
        self.training_queue_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.audit_dir / "qms_audit_log.jsonl"
        self.db_path = self.audit_dir / "qms_registry.db"
        self._init_db()

    def _init_db(self) -> None:
        with contextlib.closing(sqlite3.connect(str(self.db_path))) as conn:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS inference_runs (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        run_id TEXT NOT NULL,
                        timestamp_utc TEXT NOT NULL,
                        pipeline_version TEXT NOT NULL,
                        git_commit TEXT NOT NULL,
                        module TEXT NOT NULL,
                        profile TEXT NOT NULL,
                        study_uid_anonymized TEXT NOT NULL,
                        series_uid_anonymized TEXT NOT NULL,
                        ood_status TEXT NOT NULL,
                        triage_priority TEXT,
                        numeric_guard_passed INTEGER NOT NULL,
                        payload_json TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS monailabel_edits (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        edit_id TEXT NOT NULL,
                        timestamp_utc TEXT NOT NULL,
                        radiologist_id TEXT NOT NULL,
                        model_version TEXT NOT NULL,
                        dice_delta REAL,
                        queued_dir TEXT NOT NULL,
                        payload_json TEXT NOT NULL
                    )
                    """
                )

    def log_inference_run(
        self,
        *,
        run_id: str,
        module: str,
        profile: str,
        study_uid: Optional[str] = None,
        series_uid: Optional[str] = None,
        models_executed: Optional[Sequence[Dict[str, str]]] = None,
        ood_gate_result: Optional[Dict[str, Any]] = None,
        triage_priority: Optional[str] = None,
        numeric_guard_passed: bool = True,
        numeric_guard_violations: Optional[Sequence[str]] = None,
        sandbox_calcs_executed: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        ts = datetime.now(timezone.utc).isoformat()
        git_sha = _detect_git_commit()
        ood_status = str((ood_gate_result or {}).get("status") or "UNKNOWN")
        study_anon = _anonymize_uid(study_uid)
        series_anon = _anonymize_uid(series_uid)

        record = {
            "event_type": "INFERENCE_RUN",
            "run_id": run_id,
            "timestamp_utc": ts,
            "pipeline_version": "3.1",
            "git_commit": git_sha,
            "module": module,
            "profile": profile,
            "study_uid_anonymized": study_anon,
            "series_uid_anonymized": series_anon,
            "models_executed": list(models_executed or []),
            "ood_gate_result": ood_gate_result or {},
            "triage_priority": triage_priority,
            "numeric_guard_passed": bool(numeric_guard_passed),
            "numeric_guard_violations": list(numeric_guard_violations or []),
            "sandbox_calcs_executed": list(sandbox_calcs_executed or []),
        }
        payload_str = json.dumps(record, sort_keys=True)
        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(payload_str + "\n")

        with contextlib.closing(sqlite3.connect(str(self.db_path))) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO inference_runs (
                        run_id, timestamp_utc, pipeline_version, git_commit, module, profile,
                        study_uid_anonymized, series_uid_anonymized, ood_status, triage_priority,
                        numeric_guard_passed, payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        ts,
                        "3.1",
                        git_sha,
                        module,
                        profile,
                        study_anon,
                        series_anon,
                        ood_status,
                        triage_priority,
                        1 if numeric_guard_passed else 0,
                        payload_str,
                    ),
                )
        return record

    def log_monailabel_correction(
        self,
        *,
        radiologist_id: str,
        original_ai_mask_path: str | Path,
        edited_mask_path: str | Path,
        image_path: Optional[str | Path] = None,
        dice_delta: Optional[float] = None,
        model_version: str = "vista3d_ct_annotation_v3.1",
        task_name: str = "Task901_ClinicalFeedback",
    ) -> Dict[str, Any]:
        """Log a radiologist mask edit and copy corrected data to nnU-Net retraining queue."""
        ts = datetime.now(timezone.utc).isoformat()
        edit_id = f"edit_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{abs(hash(str(edited_mask_path))) % 10000:04d}"

        case_dir = self.training_queue_dir / task_name / edit_id
        images_tr = case_dir / "imagesTr"
        labels_tr = case_dir / "labelsTr"
        images_tr.mkdir(parents=True, exist_ok=True)
        labels_tr.mkdir(parents=True, exist_ok=True)

        orig_p = Path(original_ai_mask_path)
        edit_p = Path(edited_mask_path)
        queued_label = labels_tr / edit_p.name
        if edit_p.is_file():
            shutil.copy2(edit_p, queued_label)
        if image_path is not None and Path(image_path).is_file():
            img_p = Path(image_path)
            shutil.copy2(img_p, images_tr / img_p.name)

        record = {
            "event_type": "MONAILABEL_CORRECTION",
            "edit_id": edit_id,
            "timestamp_utc": ts,
            "pipeline_version": "3.1",
            "radiologist_id": str(radiologist_id),
            "model_version": model_version,
            "original_ai_mask_path": str(orig_p),
            "original_ai_mask_sha256": compute_model_checksum(orig_p) if orig_p.is_file() else "MISSING",
            "edited_mask_path": str(edit_p),
            "edited_mask_sha256": compute_model_checksum(edit_p) if edit_p.is_file() else "MISSING",
            "dice_delta": round(float(dice_delta), 4) if dice_delta is not None else None,
            "queued_dir": str(case_dir),
        }
        payload_str = json.dumps(record, sort_keys=True)
        with self.jsonl_path.open("a", encoding="utf-8") as f:
            f.write(payload_str + "\n")

        with contextlib.closing(sqlite3.connect(str(self.db_path))) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO monailabel_edits (
                        edit_id, timestamp_utc, radiologist_id, model_version, dice_delta, queued_dir, payload_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        edit_id,
                        ts,
                        str(radiologist_id),
                        model_version,
                        record["dice_delta"],
                        str(case_dir),
                        payload_str,
                    ),
                )
        return record
