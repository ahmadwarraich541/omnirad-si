"""
Consent-Gated Offline Radiologist Feedback Loop (`pipeline/feedback_logger.py`, v4.1.0 Sprint 7).

Strictly OFFLINE-ONLY append-only JSONL logger:
  - `ONLINE_LEARNING_ENABLED = False` — live/online model weight mutation inside `pipeline/`
    is strictly prohibited.
  - Fail-closed privacy & consent gate: rejects any record unless `consent_verified is True`
    (exact boolean check), `consent_record_id` is non-empty, and `deidentified_study_id` is
    provided.
  - Recursively rejects raw PII dictionary keys (`PatientName`, `PatientBirthDate`, `MRN`,
    `CNIC`, `PIN`, `phone`, `email`, etc.) and scrubs/blocks PII patterns inside free-text
    notes via `pipeline.clinical_context.scrub_pii_text` plus email redaction.
  - Exports versioned, SHA-256 checksummed JSONL snapshots (with optional lazy `pyarrow`
    Parquet export when installed).
  - Zero runtime tax: never imported during standard single-CT inference runs.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pipeline.clinical_context import scrub_pii_text


ONLINE_LEARNING_ENABLED = False

VALID_FEEDBACK_ACTIONS = frozenset({"ACCEPT", "EDIT", "REJECT"})

VALID_REJECT_REASONS = frozenset({
    "false_positive_vessel",
    "wrong_laterality",
    "measurement_error",
    "missed_finding",
    "artifact_misclassified",
    "contrast_artifact",
    "other",
})

FORBIDDEN_PII_KEYS = frozenset({
    "patientname",
    "patient_name",
    "patientbirthdate",
    "patient_birth_date",
    "dob",
    "date_of_birth",
    "mrn",
    "medical_record_number",
    "cnic",
    "pin",
    "phone",
    "phone_number",
    "email",
    "email_address",
    "ssn",
})

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_key_name(key: Any) -> str:
    return re.sub(r"[^a-z0-9_]", "", str(key or "").strip().lower())


def _find_forbidden_pii_key(obj: Any, path_prefix: str = "") -> Optional[str]:
    if isinstance(obj, dict):
        for k, v in obj.items():
            norm_k = _normalize_key_name(k)
            compact_k = norm_k.replace("_", "")
            full_path = f"{path_prefix}.{k}" if path_prefix else str(k)
            if norm_k in FORBIDDEN_PII_KEYS or compact_k in FORBIDDEN_PII_KEYS:
                return full_path
            nested = _find_forbidden_pii_key(v, full_path)
            if nested is not None:
                return nested
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            nested = _find_forbidden_pii_key(item, f"{path_prefix}[{idx}]")
            if nested is not None:
                return nested
    return None


def scrub_feedback_text(text: str) -> Tuple[str, bool]:
    """
    Scrub PII patterns from free-text feedback notes using `pipeline.clinical_context.scrub_pii_text`
    plus email address redaction. Returns `(scrubbed_text, was_modified)`.
    """
    orig = str(text or "")
    scrubbed = scrub_pii_text(orig)
    scrubbed = _EMAIL_RE.sub("[REDACTED_EMAIL]", scrubbed)
    return scrubbed, (scrubbed != orig.strip() if orig.strip() else False)


def _scrub_strings_recursive(obj: Any, *, strict_block_text_pii: bool, field_path: str = "") -> Any:
    if isinstance(obj, str):
        cleaned, changed = scrub_feedback_text(obj)
        if changed and strict_block_text_pii:
            raise ValueError(
                f"PII pattern detected in free-text field '{field_path or 'text'}' "
                "and blocked by strict_block_text_pii=True."
            )
        return cleaned
    if isinstance(obj, dict):
        return {
            k: _scrub_strings_recursive(
                v,
                strict_block_text_pii=strict_block_text_pii,
                field_path=f"{field_path}.{k}" if field_path else str(k),
            )
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [
            _scrub_strings_recursive(
                item,
                strict_block_text_pii=strict_block_text_pii,
                field_path=f"{field_path}[{idx}]",
            )
            for idx, item in enumerate(obj)
        ]
    return obj


def validate_feedback_payload(
    payload: Dict[str, Any],
    *,
    strict_block_text_pii: bool = False,
) -> Dict[str, Any]:
    """
    Fail-closed validation & PII scrubbing for a single offline feedback record.

    Enforces:
      - `payload["consent_verified"] is True` (strict boolean identity check)
      - non-empty string `consent_record_id`
      - non-empty string `deidentified_study_id`
      - zero raw PII keys anywhere in the payload (including nested `edit_diff`)
      - free-text PII scrubbing (or blocking when `strict_block_text_pii=True`)
      - valid `action` (`ACCEPT`, `EDIT`, `REJECT`) with required structured fields
    """
    if not isinstance(payload, dict):
        raise ValueError("Feedback payload must be a dictionary.")

    # Strict boolean identity check (rejects False, None, "true", 1)
    if payload.get("consent_verified") is not True:
        raise ValueError(
            "Consent gate failed: `consent_verified` must be strictly boolean True."
        )

    consent_id = payload.get("consent_record_id")
    if not isinstance(consent_id, str) or not consent_id.strip():
        raise ValueError(
            "Consent gate failed: `consent_record_id` must be a non-empty string."
        )

    study_id = payload.get("deidentified_study_id")
    if not isinstance(study_id, str) or not study_id.strip():
        raise ValueError(
            "Privacy gate failed: `deidentified_study_id` must be a non-empty string."
        )

    pii_key = _find_forbidden_pii_key(payload)
    if pii_key is not None:
        raise ValueError(
            f"Privacy gate failed: forbidden raw PII key '{pii_key}' detected in feedback payload."
        )

    action = str(payload.get("action") or "").strip().upper()
    if action not in VALID_FEEDBACK_ACTIONS:
        raise ValueError(
            f"Invalid feedback action '{payload.get('action')}'. "
            f"Valid actions: {sorted(VALID_FEEDBACK_ACTIONS)}"
        )

    edit_diff = payload.get("edit_diff")
    if action == "EDIT":
        if not isinstance(edit_diff, dict) or "before" not in edit_diff or "after" not in edit_diff:
            raise ValueError(
                "Action 'EDIT' requires `edit_diff` dict containing both 'before' and 'after'."
            )

    reject_reason = payload.get("reject_reason")
    if action == "REJECT":
        if not isinstance(reject_reason, str) or reject_reason.strip() not in VALID_REJECT_REASONS:
            raise ValueError(
                f"Action 'REJECT' requires `reject_reason` in {sorted(VALID_REJECT_REASONS)}, "
                f"got '{reject_reason}'."
            )
        reject_reason = reject_reason.strip()
    elif reject_reason is not None:
        reject_reason = str(reject_reason).strip() or None

    sanitized = copy.deepcopy(payload)
    sanitized["action"] = action
    sanitized["consent_verified"] = True
    sanitized["consent_record_id"] = consent_id.strip()
    sanitized["deidentified_study_id"] = study_id.strip()
    sanitized["reject_reason"] = reject_reason
    sanitized["notes"] = _scrub_strings_recursive(
        str(sanitized.get("notes") or ""),
        strict_block_text_pii=strict_block_text_pii,
        field_path="notes",
    )
    if isinstance(sanitized.get("edit_diff"), dict):
        sanitized["edit_diff"] = _scrub_strings_recursive(
            sanitized["edit_diff"],
            strict_block_text_pii=strict_block_text_pii,
            field_path="edit_diff",
        )
    if isinstance(sanitized.get("target_json"), (dict, list, str)):
        sanitized["target_json"] = _scrub_strings_recursive(
            sanitized["target_json"],
            strict_block_text_pii=strict_block_text_pii,
            field_path="target_json",
        )
    sanitized["online_learning_enabled"] = ONLINE_LEARNING_ENABLED
    return sanitized


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_snapshot_checksum(
    snapshot_jsonl_path: str | Path,
    manifest_path: str | Path,
) -> Dict[str, Any]:
    """Verify exact SHA-256 checksum and record count of an exported feedback snapshot."""
    snap_p = Path(snapshot_jsonl_path)
    man_p = Path(manifest_path)
    if not snap_p.is_file():
        raise FileNotFoundError(f"Snapshot JSONL not found: {snap_p}")
    if not man_p.is_file():
        raise FileNotFoundError(f"Snapshot manifest not found: {man_p}")

    manifest = json.loads(man_p.read_text(encoding="utf-8"))
    actual_sha = _sha256_file(snap_p)
    expected_sha = str(manifest.get("sha256") or "")
    lines = [ln for ln in snap_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    actual_count = len(lines)
    expected_count = int(manifest.get("record_count", -1))

    sha_ok = actual_sha == expected_sha
    cnt_ok = actual_count == expected_count
    return {
        "valid": bool(sha_ok and cnt_ok),
        "sha256_match": sha_ok,
        "record_count_match": cnt_ok,
        "actual_sha256": actual_sha,
        "expected_sha256": expected_sha,
        "actual_record_count": actual_count,
        "expected_record_count": expected_count,
    }


class OfflineFeedbackLogger:
    """Append-only, consent-gated, strictly offline radiologist feedback logger."""

    def __init__(
        self,
        log_path: str | Path,
        *,
        strict_block_text_pii: bool = False,
    ) -> None:
        self.log_path = Path(log_path)
        self.strict_block_text_pii = bool(strict_block_text_pii)
        self.online_learning_enabled = ONLINE_LEARNING_ENABLED

    def log_feedback(
        self,
        *,
        consent_verified: Any,
        consent_record_id: Any,
        deidentified_study_id: Any,
        action: str,
        finding_id: str,
        region: str,
        z_slice: Optional[int] = None,
        source_detector: str = "unspecified",
        verifier_status: str = "INDETERMINATE",
        operating_point: str = "balanced_youden",
        edit_diff: Optional[Dict[str, Any]] = None,
        reject_reason: Optional[str] = None,
        notes: str = "",
        target_json: Optional[Dict[str, Any]] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Validate fail-closed and append one structured feedback record to the JSONL log."""
        raw_payload: Dict[str, Any] = {
            "schema_version": "4.1.0",
            "timestamp_utc": _utc_now_iso(),
            "consent_verified": consent_verified,
            "consent_record_id": consent_record_id,
            "deidentified_study_id": deidentified_study_id,
            "action": action,
            "finding_id": str(finding_id or "").strip(),
            "region": str(region or "unspecified").strip(),
            "z_slice": int(z_slice) if z_slice is not None else None,
            "source_detector": str(source_detector or "unspecified").strip(),
            "verifier_status": str(verifier_status or "INDETERMINATE").strip(),
            "operating_point": str(operating_point or "balanced_youden").strip(),
            "edit_diff": edit_diff,
            "reject_reason": reject_reason,
            "notes": notes,
            "target_json": target_json,
        }
        if extra_metadata is not None:
            raw_payload["extra_metadata"] = extra_metadata

        validated = validate_feedback_payload(
            raw_payload,
            strict_block_text_pii=self.strict_block_text_pii,
        )
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(validated, sort_keys=True) + "\n")
        return validated

    def load_records(self) -> List[Dict[str, Any]]:
        """Read all appended JSONL feedback records."""
        if not self.log_path.is_file():
            return []
        records: List[Dict[str, Any]] = []
        for line in self.log_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s:
                records.append(json.loads(s))
        return records

    def export_snapshot(
        self,
        snapshot_dir: str | Path,
        *,
        version_tag: Optional[str] = None,
        export_parquet: bool = False,
    ) -> Dict[str, Any]:
        """
        Re-validate every record fail-closed and export a versioned, SHA-256 checksummed
        JSONL snapshot (+ optional lazy `pyarrow` Parquet copy).
        """
        raw_records = self.load_records()
        validated_records = [
            validate_feedback_payload(rec, strict_block_text_pii=self.strict_block_text_pii)
            for rec in raw_records
        ]
        tag = str(version_tag or datetime.now(timezone.utc).strftime("v%Y%m%d_%H%M%S")).strip()
        out_dir = Path(snapshot_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        jsonl_path = out_dir / f"feedback_snapshot_{tag}.jsonl"
        manifest_path = out_dir / f"feedback_snapshot_{tag}.manifest.json"
        with open(jsonl_path, "w", encoding="utf-8") as fh:
            for rec in validated_records:
                fh.write(json.dumps(rec, sort_keys=True) + "\n")

        action_counts = {"ACCEPT": 0, "EDIT": 0, "REJECT": 0}
        for rec in validated_records:
            act = str(rec.get("action") or "")
            if act in action_counts:
                action_counts[act] += 1

        parquet_path: Optional[Path] = None
        parquet_status = "NOT_REQUESTED"
        if export_parquet:
            try:
                import pyarrow as pa  # type: ignore
                import pyarrow.parquet as pq  # type: ignore

                flat_rows = [
                    {
                        "deidentified_study_id": r["deidentified_study_id"],
                        "consent_record_id": r["consent_record_id"],
                        "consent_verified": bool(r["consent_verified"]),
                        "action": r["action"],
                        "finding_id": r.get("finding_id", ""),
                        "region": r.get("region", ""),
                        "z_slice": r.get("z_slice"),
                        "source_detector": r.get("source_detector", ""),
                        "verifier_status": r.get("verifier_status", ""),
                        "operating_point": r.get("operating_point", ""),
                        "reject_reason": r.get("reject_reason"),
                        "notes": r.get("notes", ""),
                        "edit_diff_json": json.dumps(r.get("edit_diff")) if r.get("edit_diff") is not None else None,
                    }
                    for r in validated_records
                ]
                parquet_path = out_dir / f"feedback_snapshot_{tag}.parquet"
                pq.write_table(pa.Table.from_pylist(flat_rows), str(parquet_path))
                parquet_status = "EXPORTED"
            except ImportError:
                parquet_path = None
                parquet_status = "SKIPPED_PYARROW_UNAVAILABLE"

        digest = _sha256_file(jsonl_path)
        manifest: Dict[str, Any] = {
            "schema_version": "4.1.0",
            "version_tag": tag,
            "created_utc": _utc_now_iso(),
            "snapshot_jsonl_path": str(jsonl_path),
            "sha256": digest,
            "record_count": len(validated_records),
            "action_counts": action_counts,
            "parquet_status": parquet_status,
            "parquet_path": str(parquet_path) if parquet_path else None,
            "online_weight_mutation_prohibited": True,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return {
            **manifest,
            "manifest_path": str(manifest_path),
        }
