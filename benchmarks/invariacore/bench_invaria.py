"""InvariaCore v0.2.2 Benchmark Suite: CPS/SCADA, Finance (Mule + Macro Cash M*V=P*Y), and Audit (ID Recycling + Tripartite Sheaf + Nash)."""

from __future__ import annotations

import numpy as np
import invariacore as ic
import invariacore_dl as ic_dl

from benchmarks.common.profiler import SEED, get_peak_rss_mib, measure_latency_ms, save_metrics, try_import


def main() -> None:
    rng = np.random.default_rng(SEED)

    # 1. Domain Pack 1: CPS/SCADA FDIA + SheafGuard Explainability
    healthy = [[10.0, 10.0, 10.0], [11.0, 11.0, 11.0], [12.0, 12.0, 12.0]]
    sg = ic_dl.SheafGuard([(0, 1), (1, 2)])
    p50_sg, p99_sg, _ = measure_latency_ms(lambda: sg.fit(healthy, 20, 0.02, True))
    attr = sg.attribute([11.0, 11.0, 28.0])

    # 2. Domain Pack 2: Finance (Mule Zero-Capacitance + Macro Cash M*V=P*Y + Seasonality Decoupler)
    p50_fin, p99_fin, mule = measure_latency_ms(lambda: ic.mule_guard_step(95000.0, 94500.0, 100.0, 15000.0, 0.95, 5.0))
    macro_w = ic.macro_cash_witness(2.4, 1.05, 1.02, 1.04)
    decoupled = ic.decouple_macro_seasonality([1.0, 1.1, 3.8, 1.0], [(0, 1), (1, 2), (2, 3)])

    # 3. Domain Pack 3: Audit (ID Recycling + Tripartite Sheaf H^1 + Minimax Nash)
    p50_aud, p99_aud, id_rep = measure_latency_ms(lambda: ic.id_recycling_step(45.0, 12.0, 20.0))
    h1_energy = ic.tripartite_sheaf_obstruction([100.0, 50.0], [10.0, 50.0], [100.0, 50.0])
    p_star, max_adv = ic.solve_minimax_nash([[-1.0, 0.5], [0.5, -1.0]], 200, 0.1)

    rss = get_peak_rss_mib()
    assert rss <= 150.0, f"Peak RSS {rss:.2f} MiB > 150 MiB"

    results = [
        {"suite": "CPS/SCADA SheafGuard + Attribute", "engine": "InvariaCore-DL", "p50_ms": p50_sg, "p99_ms": p99_sg, "metric": f"edge1={attr[1]:.1f}"},
        {"suite": "Finance Mule + Macro Cash (M*V=P*Y)", "engine": "InvariaCore", "p50_ms": p50_fin, "p99_ms": p99_fin, "metric": f"alert={mule[3]}, witness={macro_w:.2f}, peak={max(decoupled):.2f}"},
        {"suite": "Audit ID-Recycling + Tripartite H^1 + Nash", "engine": "InvariaCore", "p50_ms": p50_aud, "p99_ms": p99_aud, "metric": f"alert={id_rep[2]}, H1={h1_energy:.1f}, adv_payoff={max_adv:.2f}"},
    ]

    # Competitor baselines on Audit/Finance binary detection proxy + SQL Rule-Based
    X = rng.normal(size=(300, 5))
    y = ((X[:, 0] > 1.0) & (np.abs(X[:, 1] - X[:, 2]) > 0.5)).astype(int)
    p50_sql, p99_sql, _ = measure_latency_ms(lambda: ((X[220:, 0] > 1.0) & (np.abs(X[220:, 1] - X[220:, 2]) > 0.5)).astype(int))
    results.append({"suite": "Audit/Finance Detection Proxy", "engine": "SQL Rule-Based", "p50_ms": p50_sql, "p99_ms": p99_sql, "metric": "static_rule"})

    for name, mod_name in [("XGBoost", "xgboost"), ("LightGBM", "lightgbm"), ("CatBoost", "catboost"), ("NGBoost", "ngboost")]:
        mod = try_import(mod_name)
        if mod is not None:
            if mod_name == "xgboost":
                m = mod.XGBClassifier(n_estimators=40, max_depth=4, verbosity=0)
            elif mod_name == "lightgbm":
                m = mod.LGBMClassifier(n_estimators=40, max_depth=4, verbose=-1)
            elif mod_name == "catboost":
                m = mod.CatBoostClassifier(iterations=40, depth=4, verbose=0)
            else:
                m = mod.NGBClassifier(n_estimators=40, verbose=False)
            p50_b, p99_b, _ = measure_latency_ms(lambda: m.fit(X[:220], y[:220]).predict(X[220:]), repeats=2)
            results.append({"suite": "Audit/Finance Detection Proxy", "engine": name, "p50_ms": p50_b, "p99_ms": p99_b, "metric": "baseline"})

    save_metrics("invariacore", {"library": "InvariaCore", "version": ic.__version__, "peak_rss_mib": round(rss, 2), "results": results})
    print(f"INVARIA_BENCH_OK | RSS={rss:.2f} MiB | H1={h1_energy:.1f} | max_adv={max_adv:.2f}")


if __name__ == "__main__":
    main()
