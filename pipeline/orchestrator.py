"""
Read-Only Tool-Calling Clinical Orchestrator (`pipeline/orchestrator.py`, v4.1 Sprint 6).

Enforces:
  - Strictly allowlisted read-only tools (`ALLOWED_READ_ONLY_TOOLS`).
  - Hard `max_tool_calls` cap (default `6`).
  - Hard-block of `26b_moe` on `colab_t4` (fail-fast `ValueError` before any model load).
  - Strict Anti-Co-Residency Barrier: unloads orchestrator VLM and calls
    `reclaim_stage_memory()` before executing any heavy 3D vision/segmentation tool
    (`run_organ_segmentation`, `run_native_crop_detector`, `fetch_prior_comparison`).
  - External Numeric Guard invariant: this module NEVER imports or calls the numeric guard.
    Final deterministic numeric verification remains strictly outside the orchestrator loop.
  - Full auditable trace persistence (`v4_orchestrator_trace.json`).
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from config.profiles import (
    DEFAULT_MEDGEMMA2_26B_MOE_MODEL_ID,
    ORCHESTRATOR_MODEL_26B_MOE,
    ORCHESTRATOR_MODEL_CHOICES,
    ORCHESTRATOR_MODEL_E4B,
    get_compute_profile,
)
from pipeline.resource_guard import reclaim_stage_memory, stage_resource_monitor


ALLOWED_READ_ONLY_TOOLS = frozenset({
    "run_organ_segmentation",
    "run_native_crop_detector",
    "fetch_prior_comparison",
    "query_clinical_context",
    "verify_candidate_visual",
})

HEAVY_VISION_TOOLS = frozenset({
    "run_organ_segmentation",
    "run_native_crop_detector",
    "fetch_prior_comparison",
})

DEFAULT_MAX_TOOL_CALLS = 6


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve_orchestrator_model(
    profile: str = "colab_t4",
    orchestrator_model: str = ORCHESTRATOR_MODEL_E4B,
    custom_26b_model_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Resolve and validate the requested orchestrator VLM against the active hardware profile.

    Hard-blocks `26b_moe` on `colab_t4` (or any profile with `allow_26b_orchestrator=False`)
    with an immediate `ValueError` so a 15 GB GPU session can never attempt to load it and OOM.
    """
    spec = get_compute_profile(profile)
    key = str(orchestrator_model or ORCHESTRATOR_MODEL_E4B).strip().lower()
    if key not in ORCHESTRATOR_MODEL_CHOICES:
        valid = ", ".join(ORCHESTRATOR_MODEL_CHOICES)
        raise ValueError(
            f"Unsupported orchestrator model '{orchestrator_model}'. Valid choices: {valid}"
        )

    if key == ORCHESTRATOR_MODEL_26B_MOE:
        if not spec.allow_26b_orchestrator:
            raise ValueError(
                f"Orchestrator model '{ORCHESTRATOR_MODEL_26B_MOE}' (26B MoE) is hard-blocked on "
                f"profile '{spec.name}' ({spec.vram_budget_gb:.1f} GB VRAM) to prevent OOM. "
                f"Use '{ORCHESTRATOR_MODEL_E4B}' on '{spec.name}' or switch to 'hospital_24gb' / 80 GB."
            )
        model_id = (
            str(custom_26b_model_id).strip()
            if custom_26b_model_id and str(custom_26b_model_id).strip()
            else (
                os.environ.get("OMNIRAD_MEDGEMMA2_26B_MODEL_ID", "").strip()
                or spec.orchestrator_26b_model_id
                or DEFAULT_MEDGEMMA2_26B_MOE_MODEL_ID
            )
        )
        return {
            "profile": spec.name,
            "model_key": key,
            "model_id": model_id,
            "load_in_4bit": True,
            "requires_80gb_or_4bit_hospital": True,
        }

    return {
        "profile": spec.name,
        "model_key": key,
        "model_id": spec.medgemma_model_id,
        "load_in_4bit": bool(spec.medgemma_load_in_4bit),
        "requires_80gb_or_4bit_hospital": False,
    }


class ClinicalToolOrchestrator:
    """
    Staged, read-only tool-calling orchestrator with strict anti-co-residency barriers
    and auditable trace logging.
    """

    def __init__(
        self,
        profile: str = "colab_t4",
        orchestrator_model: str = ORCHESTRATOR_MODEL_E4B,
        max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
        custom_26b_model_id: Optional[str] = None,
        tool_handlers: Optional[Dict[str, Callable[..., Any]]] = None,
        load_orchestrator_fn: Optional[Callable[[], Any]] = None,
        unload_orchestrator_fn: Optional[Callable[[], Any]] = None,
        audit_bucket: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        self.model_spec = resolve_orchestrator_model(
            profile=profile,
            orchestrator_model=orchestrator_model,
            custom_26b_model_id=custom_26b_model_id,
        )
        if int(max_tool_calls) < 1:
            raise ValueError(f"max_tool_calls must be >= 1, got {max_tool_calls}.")
        self.profile: str = str(self.model_spec["profile"])
        self.model_key: str = str(self.model_spec["model_key"])
        self.model_id: str = str(self.model_spec["model_id"])
        self.max_tool_calls: int = int(max_tool_calls)

        self._handlers: Dict[str, Callable[..., Any]] = {}
        for name, fn in (tool_handlers or {}).items():
            if name not in ALLOWED_READ_ONLY_TOOLS:
                raise ValueError(
                    f"Cannot register non-allowlisted tool '{name}'. "
                    f"Allowed read-only tools: {sorted(ALLOWED_READ_ONLY_TOOLS)}"
                )
            self._handlers[name] = fn

        self._load_fn = load_orchestrator_fn
        self._unload_fn = unload_orchestrator_fn
        self._audit_bucket: List[Dict[str, Any]] = audit_bucket if audit_bucket is not None else []
        self.is_loaded: bool = False
        self.tool_calls: List[Dict[str, Any]] = []
        self.rejected_calls: List[Dict[str, Any]] = []
        self.capped_calls: List[Dict[str, Any]] = []
        self.lifecycle_events: List[Dict[str, Any]] = []

    def register_tool(self, tool_name: str, handler: Callable[..., Any]) -> None:
        """Register a read-only handler strictly inside `ALLOWED_READ_ONLY_TOOLS`."""
        if tool_name not in ALLOWED_READ_ONLY_TOOLS:
            raise ValueError(
                f"Cannot register non-allowlisted tool '{tool_name}'. "
                f"Allowed read-only tools: {sorted(ALLOWED_READ_ONLY_TOOLS)}"
            )
        self._handlers[tool_name] = handler

    def load_orchestrator(self) -> None:
        """Mark orchestrator VLM resident (invoking injectable loader if configured)."""
        if self.is_loaded:
            return
        if self._load_fn is not None:
            self._load_fn()
        self.is_loaded = True
        self.lifecycle_events.append({
            "event": "load_orchestrator",
            "model_key": self.model_key,
            "model_id": self.model_id,
            "timestamp_utc": _utc_now_iso(),
        })

    def unload_orchestrator(self) -> Dict[str, float]:
        """Unload orchestrator VLM and reclaim RAM/VRAM immediately."""
        if self.is_loaded and self._unload_fn is not None:
            self._unload_fn()
        self.is_loaded = False
        mem = reclaim_stage_memory()
        self.lifecycle_events.append({
            "event": "unload_orchestrator",
            "model_key": self.model_key,
            "timestamp_utc": _utc_now_iso(),
            "ram_mb": mem.get("ram_mb", 0.0),
            "vram_allocated_mb": mem.get("vram_allocated_mb", 0.0),
        })
        return mem

    def invoke_tool(
        self,
        tool_name: str,
        args: Optional[Dict[str, Any]] = None,
        reload_after_tool: bool = True,
    ) -> Any:
        """
        Execute a single allowlisted read-only tool with anti-co-residency enforcement.

        Heavy 3D vision tools strictly force:
          `unload_orchestrator -> run_tool -> reclaim_memory -> (optional) reload_orchestrator`.
        """
        if tool_name not in ALLOWED_READ_ONLY_TOOLS:
            self.rejected_calls.append({
                "tool_name": str(tool_name),
                "reason": "NOT_IN_READ_ONLY_ALLOWLIST",
                "timestamp_utc": _utc_now_iso(),
            })
            raise ValueError(
                f"Tool '{tool_name}' is not in the read-only allowlist. "
                f"Allowed tools: {sorted(ALLOWED_READ_ONLY_TOOLS)}"
            )

        if len(self.tool_calls) >= self.max_tool_calls:
            self.capped_calls.append({
                "tool_name": tool_name,
                "reason": f"MAX_TOOL_CALLS_REACHED ({self.max_tool_calls})",
                "timestamp_utc": _utc_now_iso(),
            })
            raise RuntimeError(
                f"Orchestrator max_tool_calls cap ({self.max_tool_calls}) exceeded on '{tool_name}'."
            )

        if tool_name not in self._handlers:
            raise KeyError(f"No handler registered for allowlisted tool '{tool_name}'.")

        call_args = dict(args or {})
        heavy_barrier_enforced = False
        was_loaded = self.is_loaded
        if tool_name in HEAVY_VISION_TOOLS and self.is_loaded:
            self.unload_orchestrator()
            heavy_barrier_enforced = True
        elif tool_name in HEAVY_VISION_TOOLS:
            # Guarantee non-residency is recorded even when invoked before load
            heavy_barrier_enforced = True

        t0 = time.perf_counter()
        status = "OK"
        result: Any = None
        err_msg: Optional[str] = None
        local_before_idx = len(self._audit_bucket)
        self.lifecycle_events.append({
            "event": f"run_tool:{tool_name}",
            "orchestrator_loaded": self.is_loaded,
            "heavy_barrier_enforced": heavy_barrier_enforced,
            "timestamp_utc": _utc_now_iso(),
        })
        try:
            with stage_resource_monitor(
                f"orchestrator_tool_{tool_name}",
                audit_bucket=self._audit_bucket,
            ):
                result = self._handlers[tool_name](**call_args)
            return result
        except Exception as exc:
            status = "ERROR"
            err_msg = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            dur_sec = round(max(0.0, time.perf_counter() - t0), 4)
            mon_rec = (
                self._audit_bucket[local_before_idx]
                if len(self._audit_bucket) > local_before_idx
                else {}
            )
            ram_delta = round(
                float(mon_rec.get("ram_after_mb", 0.0)) - float(mon_rec.get("ram_before_mb", 0.0)),
                2,
            )
            vram_peak = float(mon_rec.get("vram_peak_alloc_mb", 0.0))

            if tool_name in HEAVY_VISION_TOOLS:
                mem_after = reclaim_stage_memory()
                self.lifecycle_events.append({
                    "event": "reclaim_memory",
                    "tool": tool_name,
                    "timestamp_utc": _utc_now_iso(),
                    "ram_mb": mem_after.get("ram_mb", 0.0),
                    "vram_allocated_mb": mem_after.get("vram_allocated_mb", 0.0),
                })

            self.tool_calls.append({
                "index": len(self.tool_calls) + 1,
                "tool_name": tool_name,
                "duration_sec": dur_sec,
                "ram_delta_mb": ram_delta,
                "vram_peak_alloc_mb": vram_peak,
                "heavy_barrier_enforced": heavy_barrier_enforced,
                "status": status,
                "error": err_msg,
                "timestamp_utc": _utc_now_iso(),
            })

            if tool_name in HEAVY_VISION_TOOLS and was_loaded and reload_after_tool:
                self.load_orchestrator()
                self.lifecycle_events.append({
                    "event": "reload_orchestrator",
                    "after_tool": tool_name,
                    "timestamp_utc": _utc_now_iso(),
                })

    def execute_plan(
        self,
        plan: Sequence[Dict[str, Any]],
        trace_output_path: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        """
        Execute a staged sequence of read-only tool invocations inside a guaranteed
        load -> execute -> unload lifecycle and optionally write `v4_orchestrator_trace.json`.
        """
        results: List[Dict[str, Any]] = []
        self.load_orchestrator()
        try:
            for idx, step in enumerate(plan):
                if not isinstance(step, dict):
                    continue
                t_name = str(step.get("tool_name") or step.get("tool") or "").strip()
                t_args = step.get("args") if isinstance(step.get("args"), dict) else {}
                if t_name not in ALLOWED_READ_ONLY_TOOLS:
                    self.rejected_calls.append({
                        "tool_name": t_name,
                        "reason": "NOT_IN_READ_ONLY_ALLOWLIST",
                        "timestamp_utc": _utc_now_iso(),
                    })
                    raise ValueError(
                        f"Tool '{t_name}' is not in the read-only allowlist. "
                        f"Allowed tools: {sorted(ALLOWED_READ_ONLY_TOOLS)}"
                    )
                if len(self.tool_calls) >= self.max_tool_calls:
                    for rem in plan[idx:]:
                        rem_name = str(
                            (rem.get("tool_name") or rem.get("tool") or "") if isinstance(rem, dict) else ""
                        ).strip()
                        self.capped_calls.append({
                            "tool_name": rem_name,
                            "reason": f"MAX_TOOL_CALLS_REACHED ({self.max_tool_calls})",
                            "timestamp_utc": _utc_now_iso(),
                        })
                    break
                reload_flag = idx < len(plan) - 1
                out = self.invoke_tool(t_name, args=t_args, reload_after_tool=reload_flag)
                results.append({"tool_name": t_name, "result": out})
        finally:
            self.unload_orchestrator()

        trace = self.get_trace()
        trace["results"] = results
        if trace_output_path is not None:
            p = Path(trace_output_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(trace, indent=2, default=str), encoding="utf-8")
        return trace

    def get_trace(self) -> Dict[str, Any]:
        """Return an auditable JSON-serializable execution trace."""
        return {
            "schema_version": "4.1.0-sprint6",
            "profile": self.profile,
            "model_key": self.model_key,
            "model_id": self.model_id,
            "load_in_4bit": bool(self.model_spec.get("load_in_4bit", True)),
            "allowed_tools": sorted(ALLOWED_READ_ONLY_TOOLS),
            "heavy_vision_tools": sorted(HEAVY_VISION_TOOLS),
            "max_tool_calls": self.max_tool_calls,
            "total_tool_calls": len(self.tool_calls),
            "tool_calls": list(self.tool_calls),
            "rejected_calls": list(self.rejected_calls),
            "capped_calls": list(self.capped_calls),
            "lifecycle_events": list(self.lifecycle_events),
            "resource_telemetry": list(self._audit_bucket),
            "external_numeric_guard_required": True,
            "status": "COMPLETED" if not self.rejected_calls else "COMPLETED_WITH_REJECTIONS",
        }
