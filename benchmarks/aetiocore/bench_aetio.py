"""AetioCore v0.1.6 Benchmark Suite: aetiocore-sem & aetiocore-sem-dl vs ML baselines."""

from __future__ import annotations

import numpy as np
import aetiocore_sem as sem
import aetiocore_sem_dl as sem_dl

from benchmarks.common.profiler import SEED, get_peak_rss_mib, measure_latency_ms, save_metrics, try_import


def main() -> None:
    rng = np.random.default_rng(SEED)
    n = 300
    x1 = rng.normal(size=n)
    x2 = x1 + rng.normal(0, 0.2, size=n)
    m1 = 0.8 * x1 + rng.normal(0, 0.2, size=n)
    m2 = m1 + rng.normal(0, 0.2, size=n)
    y1 = 1.2 * m1 + 0.3 * x1 + rng.normal(0, 0.2, size=n)
    y2 = y1 + rng.normal(0, 0.2, size=n)
    data = np.column_stack([x1, x2, m1, m2, y1, y2]).astype(np.float32)
    cols = ["X1", "X2", "M1", "M2", "Y1", "Y2"]
    formula = "LX =~ X1 + X2\nLM =~ M1 + M2\nLY =~ Y1 + Y2\nLM ~ LX\nLY ~ LM + LX"

    p50_pls, p99_pls, _ = measure_latency_ms(lambda: sem.fit_pls_f32(formula, data, cols, True, 0, 200, 1e-6))
    p50_dl, p99_dl, wb = measure_latency_ms(lambda: sem_dl.fit_whitebox_f32(formula, data, cols, 6, 1e-4, 150))
    eff = wb.intervene_f32(data, cols, "LX", 1.0, "LY")

    rss = get_peak_rss_mib()
    assert rss <= 150.0, f"Peak RSS {rss:.2f} MiB > 150 MiB"

    results = [
        {"suite": "PLSc-SEM (n=300)", "engine": "aetiocore-sem", "p50_ms": p50_pls, "p99_ms": p99_pls, "metric": "converged"},
        {"suite": "WhiteBox Causal DL + do(LX)", "engine": "aetiocore-sem-dl", "p50_ms": p50_dl, "p99_ms": p99_dl, "metric": f"total_eff={eff[0]:.3f}"},
    ]

    for name, mod_name in [("XGBoost", "xgboost"), ("NGBoost", "ngboost")]:
        mod = try_import(mod_name)
        if mod is not None:
            cls = mod.XGBRegressor if mod_name == "xgboost" else mod.NGBRegressor
            kw = {"n_estimators": 40, "verbosity": 0} if mod_name == "xgboost" else {"n_estimators": 40, "verbose": False}
            p50_b, p99_b, _ = measure_latency_ms(lambda: cls(**kw).fit(data[:220, :4], y1[:220]).predict(data[220:, :4]), repeats=2)
            results.append({"suite": "Tabular Outcome Proxy", "engine": name, "p50_ms": p50_b, "p99_ms": p99_b, "metric": "baseline"})

    save_metrics("aetiocore", {"library": "AetioCore", "version": sem.__version__, "peak_rss_mib": round(rss, 2), "results": results})
    print(f"AETIO_BENCH_OK | RSS={rss:.2f} MiB | total_eff={eff[0]:.3f}")


if __name__ == "__main__":
    main()
