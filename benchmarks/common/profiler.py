"""Shared benchmark profiler for CoreHub (p50/p99 latency, Peak RSS, fixed seed, graceful baseline fallback)."""

from __future__ import annotations

import json
import resource
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

SEED = 42


def get_peak_rss_mib() -> float:
    """Return process Peak RSS in MiB (macOS ru_maxrss is in bytes)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def measure_latency_ms(fn: Callable[[], Any], repeats: int = 5) -> tuple[float, float, Any]:
    """Run `fn` `repeats` times and return `(p50_ms, p99_ms, last_result)`."""
    times_ms: list[float] = []
    out = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.sort(np.asarray(times_ms, dtype=np.float64))
    p50 = float(np.percentile(arr, 50))
    p99 = float(np.percentile(arr, 99))
    return p50, p99, out


def try_import(module_name: str) -> Any | None:
    """Gracefully import optional competitor package."""
    try:
        return __import__(module_name)
    except Exception:
        return None


def save_metrics(lib_name: str, payload: dict[str, Any]) -> Path:
    """Write benchmark metrics JSON to `artifacts/<lib_name>/metrics.json`."""
    out_dir = Path("artifacts") / lib_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "metrics.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out_path
