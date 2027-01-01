"""
Lightweight Runtime Efficiency & Resource Telemetry Guard (`pipeline/resource_guard.py`, v4.1).

Zero-hard-dependency stdlib module providing:
  - `configure_runtime_efficiency(profile)`: sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
    (when CUDA active and unset) and caps CPU thread pools (`OMP_NUM_THREADS`, `MKL_NUM_THREADS`,
    `OPENBLAS_NUM_THREADS`, `NUMEXPR_NUM_THREADS`, `torch.set_num_threads`) to prevent
    Colab/workstation thrashing and multiprocessing RAM bloat.
  - `reclaim_stage_memory()`: explicit `gc.collect()` + `torch.cuda.synchronize()` +
    `torch.cuda.empty_cache()` + `torch.cuda.ipc_collect()` + Linux `malloc_trim(0)`.
  - `stage_resource_monitor(stage_name, audit_bucket, ...)`: context manager recording
    `wall_sec`, `ram_before_mb`, `ram_peak_mb`, `ram_after_mb`, `vram_peak_alloc_mb`,
    `vram_peak_reserved_mb`, `vram_after_mb`, and emitting leak warnings when post-unload
    VRAM exceeds `512 MB` or RAM grows abnormally.
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
import os
import sys
import time
from typing import Any, Dict, Iterator, List, Optional


def get_process_ram_mb() -> float:
    """Measure current process CPU RSS memory in MiB with zero mandatory external dependencies."""
    try:
        import psutil  # type: ignore

        return float(psutil.Process().memory_info().rss) / (1024 ** 2)
    except Exception:
        pass

    if sys.platform.startswith("linux"):
        try:
            with open("/proc/self/status", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        parts = line.split()
                        if len(parts) >= 2:
                            return float(parts[1]) / 1024.0
        except Exception:
            pass
    elif sys.platform == "win32":
        try:
            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_uint32),
                    ("PageFaultCount", ctypes.c_uint32),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _PMC()
            pmc.cb = ctypes.sizeof(pmc)
            kernel32 = ctypes.windll.kernel32
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            handle = kernel32.GetCurrentProcess()
            get_pmi = ctypes.windll.psapi.GetProcessMemoryInfo
            get_pmi.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
            get_pmi.restype = ctypes.c_int
            if get_pmi(handle, ctypes.byref(pmc), pmc.cb):
                return float(pmc.WorkingSetSize) / (1024 ** 2)
        except Exception:
            pass
    return 0.0


def get_gpu_vram_mb() -> Dict[str, Any]:
    """Return current and peak GPU VRAM metrics in MiB (zeros when CUDA is unavailable)."""
    try:
        import torch

        if torch.cuda.is_available():
            return {
                "cuda_available": True,
                "allocated_mb": round(float(torch.cuda.memory_allocated(0)) / (1024 ** 2), 2),
                "reserved_mb": round(float(torch.cuda.memory_reserved(0)) / (1024 ** 2), 2),
                "peak_allocated_mb": round(float(torch.cuda.max_memory_allocated(0)) / (1024 ** 2), 2),
                "peak_reserved_mb": round(float(torch.cuda.max_memory_reserved(0)) / (1024 ** 2), 2),
            }
    except Exception:
        pass
    return {
        "cuda_available": False,
        "allocated_mb": 0.0,
        "reserved_mb": 0.0,
        "peak_allocated_mb": 0.0,
        "peak_reserved_mb": 0.0,
    }


def configure_runtime_efficiency(
    profile: str = "colab_t4",
    cuda_active: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Configure anti-thrashing CPU thread caps, DataLoader worker limits, and CUDA allocator
    fragmentation protection at pipeline startup.
    """
    prof = str(profile or "colab_t4").strip().lower()
    if prof == "colab_t4":
        cpu_threads = 2
        dataloader_workers = 0
    else:
        total_cpus = os.cpu_count() or 4
        cpu_threads = min(8, max(2, total_cpus // 2))
        dataloader_workers = 1

    for env_key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(env_key, str(cpu_threads))

    cuda_ok = cuda_active
    if cuda_ok is None:
        try:
            import torch

            cuda_ok = bool(torch.cuda.is_available())
        except Exception:
            cuda_ok = False

    if cuda_ok:
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    try:
        import torch

        if hasattr(torch, "set_num_threads"):
            torch.set_num_threads(cpu_threads)
    except Exception:
        pass

    return {
        "profile": prof,
        "cpu_threads": cpu_threads,
        "dataloader_num_workers": dataloader_workers,
        "cuda_active": bool(cuda_ok),
        "cuda_alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
    }


def reclaim_stage_memory() -> Dict[str, float]:
    """Release Python objects, OS heap pages (Linux `malloc_trim(0)`), and CUDA caches/IPC pools."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass

    if sys.platform.startswith("linux"):
        try:
            libc = ctypes.CDLL("libc.so.6")
            libc.malloc_trim(0)
        except Exception:
            pass

    vram = get_gpu_vram_mb()
    return {
        "ram_mb": round(get_process_ram_mb(), 2),
        "vram_allocated_mb": float(vram["allocated_mb"]),
        "vram_reserved_mb": float(vram["reserved_mb"]),
    }


@contextlib.contextmanager
def stage_resource_monitor(
    stage_name: str,
    audit_bucket: Optional[List[Dict[str, Any]]] = None,
    vram_leak_warn_mb: float = 512.0,
    ram_leak_warn_mb: float = 2048.0,
    check_leak: bool = True,
) -> Iterator[Dict[str, Any]]:
    """
    Context manager capturing wall time, CPU RAM, and GPU VRAM per pipeline stage.
    Appends telemetry record to `audit_bucket` and emits concise `[RESOURCE]` warnings on leaks.
    """
    cuda_ok = False
    try:
        import torch

        if torch.cuda.is_available():
            cuda_ok = True
            torch.cuda.reset_peak_memory_stats(0)
    except Exception:
        pass

    ram_before = get_process_ram_mb()
    t0 = time.perf_counter()
    record: Dict[str, Any] = {
        "stage": str(stage_name),
        "wall_sec": 0.0,
        "ram_before_mb": round(ram_before, 2),
        "ram_peak_mb": round(ram_before, 2),
        "ram_after_mb": round(ram_before, 2),
        "vram_peak_alloc_mb": 0.0,
        "vram_peak_reserved_mb": 0.0,
        "vram_after_mb": 0.0,
        "warnings": [],
    }
    try:
        yield record
    finally:
        wall = max(0.0, time.perf_counter() - t0)
        ram_after = get_process_ram_mb()
        ram_peak = max(ram_before, ram_after, float(record.get("ram_peak_mb") or 0.0))
        vram = get_gpu_vram_mb()
        record["wall_sec"] = round(wall, 3)
        record["ram_after_mb"] = round(ram_after, 2)
        record["ram_peak_mb"] = round(ram_peak, 2)
        record["vram_peak_alloc_mb"] = float(vram["peak_allocated_mb"]) if cuda_ok else 0.0
        record["vram_peak_reserved_mb"] = float(vram["peak_reserved_mb"]) if cuda_ok else 0.0
        record["vram_after_mb"] = float(vram["allocated_mb"]) if cuda_ok else 0.0

        warnings: List[str] = []
        if check_leak and cuda_ok and record["vram_after_mb"] > float(vram_leak_warn_mb):
            msg = (
                f"vram_leak_warning: stage '{stage_name}' left {record['vram_after_mb']:.1f} MB "
                f"VRAM allocated (> {float(vram_leak_warn_mb):.1f} MB threshold)."
            )
            warnings.append(msg)
            print(f"[RESOURCE] {msg}", flush=True)
        if check_leak and (ram_after - ram_before) > float(ram_leak_warn_mb):
            msg = (
                f"ram_leak_warning: stage '{stage_name}' grew RAM by "
                f"{(ram_after - ram_before):.1f} MB (> {float(ram_leak_warn_mb):.1f} MB threshold)."
            )
            warnings.append(msg)
            print(f"[RESOURCE] {msg}", flush=True)

        record["warnings"] = warnings
        if audit_bucket is not None:
            audit_bucket.append(record)
