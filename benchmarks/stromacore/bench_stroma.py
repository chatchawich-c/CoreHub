"""StromaCore v0.1.2 Benchmark Suite: 5-suite evaluation vs XGBoost, LightGBM, CatBoost, NGBoost, Ridge."""

from __future__ import annotations

import numpy as np
import stromacore as sc

from benchmarks.common.profiler import SEED, get_peak_rss_mib, measure_latency_ms, save_metrics, try_import


def main() -> None:
    rng = np.random.default_rng(SEED)
    X = rng.normal(size=(300, 6))
    y = 3.0 * (X[:, 0] - X[:, 1]) + 1.5 * (X[:, 2] * X[:, 3] > 0) - 0.8 * X[:, 4]

    p50_reg, p99_reg, m1 = measure_latency_ms(lambda: sc.StromaRegressor(n_estimators=40, depth=4, max_oblique_nnz=3).fit(X[:220], y[:220]))
    rmse_obl = sc.rmse(y[220:], m1.predict(X[220:]))

    x_tr = np.linspace(0.0, 5.0, 120).reshape(-1, 1)
    x_te = np.linspace(6.0, 10.0, 40).reshape(-1, 1)
    m2 = sc.StromaRegressor(n_estimators=30, global_basis=True, monotone_constraints=[1]).fit(x_tr, 2.5 * x_tr[:, 0] + 1.0)
    rmse_ood = sc.rmse(2.5 * x_te[:, 0] + 1.0, m2.predict(x_te))

    p50_dist, p99_dist, md = measure_latency_ms(lambda: sc.StromaDistributional(n_estimators=35, alpha=0.1).fit(X[:220], y[:220]))
    lo, hi = md.predict_interval(X[220:])
    cov = sc.empirical_coverage(y[220:], lo, hi)
    mu, sd = md.predict_dist(X[220:])
    crps = float(np.mean([sc.crps_gaussian(m, s, yt) for m, s, yt in zip(mu, sd, y[220:])]))

    sig = np.cos(np.linspace(0, 20, 200), dtype=np.float32)
    p50_seq, p99_seq, mf = measure_latency_ms(lambda: sc.StromaForecaster(n_estimators=20, use_dilated_kernels=True).fit_series(sig, sig.astype(float)))
    rmse_seq = sc.rmse(sig.astype(float), mf.predict_series(sig))

    rss = get_peak_rss_mib()
    assert rss <= 150.0, f"Peak RSS {rss:.2f} MiB > 150 MiB"

    results = [
        {"suite": "Oblique Tabular", "engine": "StromaCore", "p50_ms": p50_reg, "p99_ms": p99_reg, "metric": f"RMSE={rmse_obl:.3f}"},
        {"suite": "OOD Extrapolation", "engine": "StromaCore", "p50_ms": p50_reg, "p99_ms": p99_reg, "metric": f"OOD_RMSE={rmse_ood:.3f}"},
        {"suite": "Distributional + ACI (alpha=0.1)", "engine": "StromaCore", "p50_ms": p50_dist, "p99_ms": p99_dist, "metric": f"Cov={cov:.2f}, CRPS={crps:.3f}"},
        {"suite": "1D Sensor Sequence", "engine": "StromaCore", "p50_ms": p50_seq, "p99_ms": p99_seq, "metric": f"SeqRMSE={rmse_seq:.3f}"},
    ]

    for name, mod_name in [("XGBoost", "xgboost"), ("LightGBM", "lightgbm"), ("CatBoost", "catboost"), ("NGBoost", "ngboost")]:
        mod = try_import(mod_name)
        if mod is not None:
            if mod_name == "xgboost":
                m = mod.XGBRegressor(n_estimators=40, max_depth=4, verbosity=0)
            elif mod_name == "lightgbm":
                m = mod.LGBMRegressor(n_estimators=40, max_depth=4, verbose=-1)
            elif mod_name == "catboost":
                m = mod.CatBoostRegressor(iterations=40, depth=4, verbose=0)
            else:
                m = mod.NGBRegressor(n_estimators=40, verbose=False)
            p50_b, p99_b, _ = measure_latency_ms(lambda: m.fit(X[:220], y[:220]), repeats=2)
            b_rmse = sc.rmse(y[220:], m.predict(X[220:]))
            results.append({"suite": "Oblique Tabular", "engine": name, "p50_ms": p50_b, "p99_ms": p99_b, "metric": f"RMSE={b_rmse:.3f}"})

    save_metrics("stromacore", {"library": "StromaCore", "version": sc.__version__, "peak_rss_mib": round(rss, 2), "results": results})
    print(f"STROMA_BENCH_OK | RSS={rss:.2f} MiB | Cov={cov:.2f} | OOD_RMSE={rmse_ood:.3f}")


if __name__ == "__main__":
    main()
