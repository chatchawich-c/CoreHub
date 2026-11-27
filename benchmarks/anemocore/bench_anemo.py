"""AnemoCore v0.3.5 Benchmark Suite: Weibull, Wake Gradients, IEC 61400-15-1 AEP, P53 Laplace-SARIMAX."""

from __future__ import annotations

import numpy as np
import anemocore as ac

from benchmarks.common.profiler import SEED, get_peak_rss_mib, measure_latency_ms, save_metrics, try_import


def main() -> None:
    rng = np.random.default_rng(SEED)
    wind = rng.weibull(2.2, size=2000) * 8.5

    p50_w, p99_w, (k_hat, c_hat) = measure_latency_ms(lambda: ac.fit_weibull(wind.tolist()))
    p50_g, p99_g, grad = measure_latency_ms(lambda: ac.py_wake_analytic_gradients(0.8, 0.04, 126.0, 630.0, 20.0, 0.0, 0.1))
    p50_aep, p99_aep, aep = measure_latency_ms(lambda: ac.py_estimate_bankable_aep_iec(25000.0, [0.03, 0.04], [4.0, 3.0], 22800.0))

    coords = [(float(i * 500), float((i % 3) * 500)) for i in range(6)]
    residuals = [rng.normal(0.0, 1.0, size=64).tolist() for _ in range(6)]
    p50_sar, p99_sar, dg = measure_latency_ms(lambda: ac.py_laplace_sarimax_dual_guard(residuals, coords))

    rss = get_peak_rss_mib()
    assert rss <= 150.0, f"Peak RSS {rss:.2f} MiB > 150 MiB"

    results = [
        {"suite": "Weibull-MLE (n=2000)", "engine": "AnemoCore", "p50_ms": p50_w, "p99_ms": p99_w, "metric": f"k={k_hat:.2f}, c={c_hat:.2f}"},
        {"suite": "Wake Analytic Gradients", "engine": "AnemoCore", "p50_ms": p50_g, "p99_ms": p99_g, "metric": f"grad0={grad[0]:.4e}"},
        {"suite": "IEC 61400-15-1 Bankable AEP", "engine": "AnemoCore", "p50_ms": p50_aep, "p99_ms": p99_aep, "metric": f"P50={aep[1]:.1f} MWh"},
        {"suite": "P53 Laplace-SARIMAX Dual-Guard", "engine": "AnemoCore", "p50_ms": p50_sar, "p99_ms": p99_sar, "metric": f"alarms={sum(dg[5])}"},
    ]

    # Optional ML baselines on wind-power proxy
    X = rng.normal(size=(400, 4))
    y = 0.5 * 1.225 * np.pi * (63.0 ** 2) * np.clip(X[:, 0] + 8.0, 3.0, 25.0) ** 3 * 0.42 / 1e6
    for name, mod_name in [("LightGBM", "lightgbm"), ("NGBoost", "ngboost")]:
        mod = try_import(mod_name)
        if mod is not None:
            cls = mod.LGBMRegressor if mod_name == "lightgbm" else mod.NGBRegressor
            kw = {"n_estimators": 40, "verbose": -1} if mod_name == "lightgbm" else {"n_estimators": 40, "verbose": False}
            p50_b, p99_b, _ = measure_latency_ms(lambda: cls(**kw).fit(X[:300], y[:300]).predict(X[300:]), repeats=2)
            results.append({"suite": "Power Proxy Regression", "engine": name, "p50_ms": p50_b, "p99_ms": p99_b, "metric": "baseline"})

    save_metrics("anemocore", {"library": "AnemoCore", "version": ac.__version__, "peak_rss_mib": round(rss, 2), "results": results})
    print(f"ANEMO_BENCH_OK | RSS={rss:.2f} MiB | suites={len(results)}")


if __name__ == "__main__":
    main()
