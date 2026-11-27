"""Shared benchmark profiler for CoreHub v0.1.1 (Fit vs Infer p50/p99, Peak RSS, binary metrics)."""

from __future__ import annotations

import json
import resource
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

SEED = 42


def get_peak_rss_mb() -> float:
    """Return process Peak RSS in MiB (macOS ru_maxrss is in bytes)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def measure_fit_infer_ms(
    fit_fn: Callable[[], Any] | None,
    infer_fn: Callable[[Any], Any],
    repeats: int = 5,
    warmup: int = 1,
) -> tuple[float, float, float, Any]:
    """Measure one-time `fit_ms` and `repeats` of `infer_fn` (after `warmup`), returning `(fit_ms, p50_ms, p99_ms, last_out)`."""
    if fit_fn is not None:
        t0 = time.perf_counter()
        model = fit_fn()
        fit_ms = (time.perf_counter() - t0) * 1000.0
    else:
        model = None
        fit_ms = 0.0

    for _ in range(max(0, warmup)):
        infer_fn(model)

    times_ms: list[float] = []
    out = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = infer_fn(model)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.sort(np.asarray(times_ms, dtype=np.float64))
    return fit_ms, float(np.percentile(arr, 50)), float(np.percentile(arr, 99)), out


def compute_binary_metrics(y_true: np.ndarray, y_score: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    """Return `(auroc, f1, far)` for binary anomaly detection."""
    yt = np.asarray(y_true, dtype=int)
    ys = np.asarray(y_score, dtype=float)
    yp = np.asarray(y_pred, dtype=int)
    auroc = float(roc_auc_score(yt, ys)) if len(np.unique(yt)) > 1 else 0.5
    f1 = float(f1_score(yt, yp, zero_division=0))
    neg = yt == 0
    far = float(np.mean(yp[neg] == 1)) if np.any(neg) else 0.0
    return auroc, f1, far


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
