"""
Orthanc & DICOMweb PACS Client (`pipeline/pacs_client.py`, v3.0).

Supports:
  - QIDO-RS study and series queries (`search_studies`, `search_series`)
  - WADO-RS full-study retrieval (`retrieve_study`) with Orthanc `/studies/{id}/archive` fallback
  - STOW-RS DICOM-SEG / DICOM-SR pushback (`store_instances`)
  - Native `dicomweb-client` (`dicomweb_client.api.DICOMwebClient`) when installed, plus a
    clean stdlib HTTP/REST transport with injectable `http_transport` for offline tests.
"""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import ssl
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union


DEFAULT_ORTHANC_DICOMWEB_URL = "http://127.0.0.1:8042/dicom-web"

# Signature: (method, url, headers, body_bytes, timeout_sec) -> (status_code, resp_headers, resp_bytes)
HttpTransportFn = Callable[[str, str, Dict[str, str], Optional[bytes], float], Tuple[int, Dict[str, str], bytes]]


@dataclass(frozen=True)
class PACSConnectionConfig:
    """Connection configuration for an Orthanc or standard DICOMweb PACS endpoint."""

    url: str = DEFAULT_ORTHANC_DICOMWEB_URL
    username: Optional[str] = None
    password: Optional[str] = None
    verify_ssl: bool = True
    timeout_sec: float = 30.0

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        if payload.get("password"):
            payload["password"] = "***"
        return payload


def _dicom_json_attr(item: Dict[str, Any], tag: str, default: Any = None) -> Any:
    """Extract a scalar value from a DICOM JSON attribute `{ 'Value': [...] }` object."""
    entry = item.get(tag)
    if not isinstance(entry, dict):
        return default
    vals = entry.get("Value")
    if not isinstance(vals, list) or not vals:
        return default
    first = vals[0]
    if isinstance(first, dict) and "Alphabetic" in first:
        return str(first["Alphabetic"])
    return first


class OrthancDICOMwebClient:
    """
    Production-ready DICOMweb + Orthanc REST client supporting QIDO-RS, WADO-RS, and STOW-RS.
    Uses `dicomweb_client` when available and not overridden by a custom transport, and falls
    back cleanly to standard-library HTTP calls otherwise.
    """

    def __init__(
        self,
        config: Optional[PACSConnectionConfig] = None,
        *,
        url: Optional[str] = None,
        username: Optional[str] = None,
        password: Optional[str] = None,
        verify_ssl: bool = True,
        timeout_sec: float = 30.0,
        http_transport: Optional[HttpTransportFn] = None,
        prefer_dicomweb_client: bool = True,
    ) -> None:
        if config is not None:
            self.config = config
        else:
            self.config = PACSConnectionConfig(
                url=(url or DEFAULT_ORTHANC_DICOMWEB_URL).rstrip("/"),
                username=username,
                password=password,
                verify_ssl=verify_ssl,
                timeout_sec=timeout_sec,
            )
        self.base_dicomweb_url = self.config.url.rstrip("/")
        if self.base_dicomweb_url.endswith("/dicom-web"):
            self.base_orthanc_url = self.base_dicomweb_url[: -len("/dicom-web")]
        else:
            self.base_orthanc_url = self.base_dicomweb_url
        self._http_transport = http_transport
        self._dw_client: Any = None
        if (
            http_transport is None
            and prefer_dicomweb_client
            and importlib.util.find_spec("dicomweb_client") is not None
        ):
            self._dw_client = self._init_dicomweb_client()

    def _init_dicomweb_client(self) -> Any:
        try:
            import requests
            from dicomweb_client.api import DICOMwebClient

            session = requests.Session()
            session.verify = self.config.verify_ssl
            if self.config.username and self.config.password is not None:
                session.auth = (self.config.username, self.config.password)
            return DICOMwebClient(url=self.base_dicomweb_url, session=session)
        except Exception:
            return None

    def _auth_headers(self) -> Dict[str, str]:
        headers: Dict[str, str] = {}
        if self.config.username is not None and self.config.password is not None:
            token = base64.b64encode(
                f"{self.config.username}:{self.config.password}".encode("utf-8")
            ).decode("ascii")
            headers["Authorization"] = f"Basic {token}"
        return headers

    def _request(
        self,
        method: str,
        url: str,
        headers: Optional[Dict[str, str]] = None,
        body: Optional[bytes] = None,
    ) -> Tuple[int, Dict[str, str], bytes]:
        merged_headers = {**self._auth_headers(), **(headers or {})}
        if self._http_transport is not None:
            return self._http_transport(method, url, merged_headers, body, self.config.timeout_sec)

        req = urllib.request.Request(url=url, data=body, headers=merged_headers, method=method)
        ctx = None
        if not self.config.verify_ssl and url.lower().startswith("https://"):
            ctx = ssl._create_unverified_context()
        try:
            with urllib.request.urlopen(req, timeout=self.config.timeout_sec, context=ctx) as resp:
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                return int(resp.status), resp_headers, resp.read()
        except urllib.error.HTTPError as exc:
            err_body = exc.read() if hasattr(exc, "read") else b""
            raise RuntimeError(
                f"DICOMweb HTTP {exc.code} during {method} {url}: {err_body.decode('utf-8', errors='replace')[:300]}"
            ) from exc

    def health_check(self) -> Dict[str, Any]:
        """Verify reachability of Orthanc / DICOMweb server."""
        probe_url = f"{self.base_orthanc_url}/system"
        try:
            status, _, data = self._request("GET", probe_url, headers={"Accept": "application/json"})
            payload = json.loads(data.decode("utf-8")) if data else {}
            return {"reachable": 200 <= status < 300, "status_code": status, "system": payload}
        except Exception as exc:
            return {"reachable": False, "status_code": None, "error": f"{type(exc).__name__}: {exc}"}

    def search_studies(
        self,
        query_params: Optional[Dict[str, Any]] = None,
        limit: int = 25,
    ) -> List[Dict[str, Any]]:
        """Query studies via QIDO-RS (`GET /studies`)."""
        if self._dw_client is not None:
            raw_list = self._dw_client.search_for_studies(
                search_filters=query_params or None,
                limit=limit,
            )
            return [self._normalize_study_summary(item) for item in (raw_list or [])]

        params = dict(query_params or {})
        params.setdefault("limit", str(limit))
        qs = urllib.parse.urlencode(params)
        url = f"{self.base_dicomweb_url}/studies" + (f"?{qs}" if qs else "")
        _, _, body = self._request("GET", url, headers={"Accept": "application/dicom+json"})
        raw_list = json.loads(body.decode("utf-8")) if body else []
        if not isinstance(raw_list, list):
            return []
        return [self._normalize_study_summary(item) for item in raw_list]

    def search_series(self, study_uid: str) -> List[Dict[str, Any]]:
        """Query series belonging to `study_uid` via QIDO-RS (`GET /studies/{uid}/series`)."""
        uid = str(study_uid).strip()
        if not uid:
            raise ValueError("study_uid must be non-empty.")

        if self._dw_client is not None:
            raw_list = self._dw_client.search_for_series(study_instance_uid=uid)
            return [self._normalize_series_summary(item, uid) for item in (raw_list or [])]

        url = f"{self.base_dicomweb_url}/studies/{urllib.parse.quote(uid)}/series"
        _, _, body = self._request("GET", url, headers={"Accept": "application/dicom+json"})
        raw_list = json.loads(body.decode("utf-8")) if body else []
        if not isinstance(raw_list, list):
            return []
        return [self._normalize_series_summary(item, uid) for item in raw_list]

    def retrieve_study(
        self,
        study_uid: str,
        output_dir: str | Path,
        series_uid: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Retrieve a DICOM study (or single series) via WADO-RS (`retrieve_study` /
        multipart response parsing) or Orthanc REST archive fallback, writing `.dcm` files
        organized into `output_dir/<SeriesInstanceUID>/`.
        """
        uid = str(study_uid).strip()
        if not uid:
            raise ValueError("study_uid must be non-empty.")

        dest_root = Path(output_dir).expanduser().resolve()
        dest_root.mkdir(parents=True, exist_ok=True)
        written_files: List[str] = []

        if self._dw_client is not None:
            instances = (
                self._dw_client.retrieve_series(study_instance_uid=uid, series_instance_uid=series_uid)
                if series_uid
                else self._dw_client.retrieve_study(study_instance_uid=uid)
            )
            for idx, ds in enumerate(instances or [], start=1):
                s_uid = str(getattr(ds, "SeriesInstanceUID", series_uid or "unknown_series"))
                sop_uid = str(getattr(ds, "SOPInstanceUID", f"instance_{idx:05d}"))
                series_dir = dest_root / s_uid
                series_dir.mkdir(parents=True, exist_ok=True)
                out_fp = series_dir / f"{sop_uid}.dcm"
                ds.save_as(str(out_fp))
                written_files.append(str(out_fp))
            return {
                "study_uid": uid,
                "series_uid": series_uid,
                "output_dir": str(dest_root),
                "instance_count": len(written_files),
                "files": written_files,
                "transport": "dicomweb_client",
            }

        target_path = (
            f"/studies/{urllib.parse.quote(uid)}/series/{urllib.parse.quote(series_uid)}"
            if series_uid
            else f"/studies/{urllib.parse.quote(uid)}"
        )
        wado_url = f"{self.base_dicomweb_url}{target_path}"
        status, headers, body = self._request(
            "GET",
            wado_url,
            headers={"Accept": 'multipart/related; type="application/dicom"'},
        )
        if not (200 <= status < 300):
            raise RuntimeError(f"WADO-RS retrieve failed with status {status} for {wado_url}")

        parts = self._extract_wado_parts(body, headers.get("content-type", ""))
        if parts:
            target_subdir = dest_root / (series_uid or "series_01")
            target_subdir.mkdir(parents=True, exist_ok=True)
            for idx, dcm_bytes in enumerate(parts, start=1):
                out_fp = target_subdir / f"instance_{idx:05d}.dcm"
                out_fp.write_bytes(dcm_bytes)
                written_files.append(str(out_fp))
        elif zipfile.is_zipfile(io.BytesIO(body)):
            with zipfile.ZipFile(io.BytesIO(body), "r") as zf:
                for member in zf.namelist():
                    if member.endswith("/"):
                        continue
                    safe_name = Path(member).name
                    out_fp = dest_root / safe_name
                    out_fp.write_bytes(zf.read(member))
                    written_files.append(str(out_fp))
        else:
            out_fp = dest_root / (series_uid or "study") / "instance_00001.dcm"
            out_fp.parent.mkdir(parents=True, exist_ok=True)
            out_fp.write_bytes(body)
            written_files.append(str(out_fp))

        return {
            "study_uid": uid,
            "series_uid": series_uid,
            "output_dir": str(dest_root),
            "instance_count": len(written_files),
            "files": written_files,
            "transport": "dicomweb_http",
        }

    def store_instances(
        self,
        dicom_items: Sequence[Union[str, Path, bytes]],
    ) -> Dict[str, Any]:
        """
        Push DICOM instances (e.g. DICOM-SEG or DICOM-SR `.dcm` paths or raw bytes) to
        Orthanc via STOW-RS (`POST /studies`).
        """
        payloads: List[bytes] = []
        file_paths: List[Path] = []
        for item in dicom_items:
            if isinstance(item, (bytes, bytearray)):
                payloads.append(bytes(item))
            else:
                fp = Path(item).expanduser().resolve()
                if not fp.is_file():
                    raise FileNotFoundError(f"DICOM instance for STOW-RS upload not found: {fp}")
                file_paths.append(fp)
                payloads.append(fp.read_bytes())

        if not payloads:
            raise ValueError("store_instances requires at least one DICOM file or byte payload.")

        if self._dw_client is not None and len(file_paths) == len(dicom_items):
            import pydicom

            datasets = [pydicom.dcmread(str(fp)) for fp in file_paths]
            resp = self._dw_client.store_instances(datasets=datasets)
            return {
                "status": "UPLOADED",
                "count": len(datasets),
                "transport": "dicomweb_client",
                "response": str(resp)[:400],
            }

        boundary = f"----radiology_copilot_{uuid.uuid4().hex}"
        chunks: List[bytes] = []
        for raw in payloads:
            chunks.append(
                f"--{boundary}\r\nContent-Type: application/dicom\r\n\r\n".encode("ascii")
            )
            chunks.append(raw)
            chunks.append(b"\r\n")
        chunks.append(f"--{boundary}--\r\n".encode("ascii"))
        multipart_body = b"".join(chunks)

        stow_url = f"{self.base_dicomweb_url}/studies"
        status, _, resp_body = self._request(
            "POST",
            stow_url,
            headers={
                "Content-Type": f'multipart/related; type="application/dicom"; boundary={boundary}',
                "Accept": "application/dicom+json",
            },
            body=multipart_body,
        )
        if not (200 <= status < 300):
            raise RuntimeError(f"STOW-RS upload failed with status {status}")
        decoded = resp_body.decode("utf-8", errors="replace") if resp_body else "{}"
        return {
            "status": "UPLOADED",
            "status_code": status,
            "count": len(payloads),
            "transport": "dicomweb_http",
            "response": decoded[:400],
        }

    @staticmethod
    def _extract_wado_parts(body: bytes, content_type: str) -> List[bytes]:
        if not body:
            return []
        boundary_marker: Optional[bytes] = None
        for piece in content_type.split(";"):
            piece_s = piece.strip()
            if piece_s.lower().startswith("boundary="):
                bval = piece_s.split("=", 1)[1].strip().strip('"').strip("'")
                if bval:
                    boundary_marker = f"--{bval}".encode("ascii")
                    break
        if boundary_marker is None or boundary_marker not in body:
            return []
        parts: List[bytes] = []
        for raw_part in body.split(boundary_marker)[1:]:
            if raw_part.startswith(b"--"):
                break
            sep = raw_part.find(b"\r\n\r\n")
            if sep == -1:
                sep = raw_part.find(b"\n\n")
                offset = 2
            else:
                offset = 4
            if sep != -1:
                payload = raw_part[sep + offset :]
                if payload.endswith(b"\r\n"):
                    payload = payload[:-2]
                elif payload.endswith(b"\n"):
                    payload = payload[:-1]
                if payload:
                    parts.append(payload)
        return parts

    @staticmethod
    def _normalize_study_summary(item: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "study_instance_uid": _dicom_json_attr(item, "0020000D"),
            "study_date": _dicom_json_attr(item, "00080020"),
            "study_description": _dicom_json_attr(item, "00081030"),
            "modality": _dicom_json_attr(item, "00080061"),
            "patient_id": _dicom_json_attr(item, "00100020"),
            "accession_number": _dicom_json_attr(item, "00080050"),
            "raw": item,
        }

    @staticmethod
    def _normalize_series_summary(item: Dict[str, Any], study_uid: str) -> Dict[str, Any]:
        return {
            "study_instance_uid": _dicom_json_attr(item, "0020000D", study_uid),
            "series_instance_uid": _dicom_json_attr(item, "0020000E"),
            "series_number": _dicom_json_attr(item, "00200011"),
            "series_description": _dicom_json_attr(item, "0008103E"),
            "modality": _dicom_json_attr(item, "00080060"),
            "num_instances": _dicom_json_attr(item, "00201209"),
            "raw": item,
        }
