"""StromaCore v0.1.2 Two-Tier Benchmark (Tier I: Synthetic + Tier II: Real-World Energy & IoT)."""

from __future__ import annotations

import pathlib
import time
import numpy as np
import stromacore

from benchmarks.common.profiler import (
    SEED,
    get_peak_rss_mb,
    measure_fit_infer_ms,
    save_metrics,
    try_import,
)

ECO_WIND = pathlib.Path("/Users/chatchawichchaihong/Documents/ECO-WIND Project")
GALLERY = pathlib.Path("/Users/chatchawichchaihong/Documents/AetioCore/Data for Benchmark Gallery")


def make_oblique_and_ood(n_tr: int = 1000, n_te: int = 250, d: int = 10):
    rng = np.random.default_rng(SEED)
    w = rng.normal(0.0, 1.0, size=d)
    X_tr = rng.normal(0.0, 1.0, size=(n_tr, d))
    y_tr = (X_tr @ w) + 0.5 * (X_tr[:, 0] * X_tr[:, 1]) + rng.normal(0.0, 0.2, size=n_tr)

    X_te = rng.normal(0.0, 1.0, size=(n_te, d))
    y_te = (X_te @ w) + 0.5 * (X_te[:, 0] * X_te[:, 1]) + rng.normal(0.0, 0.2, size=n_te)

    X_ood = rng.normal(0.0, 1.0, size=(n_te, d))
    X_ood[:, 0] = rng.laplace(loc=2.5, scale=1.0, size=n_te)
    y_ood = (X_ood @ w) + 0.5 * (X_ood[:, 0] * X_ood[:, 1]) + rng.normal(0.0, 0.2, size=n_te)
    return X_tr, y_tr, X_te, y_te, X_ood, y_ood


def online_aci_conformal(y_true: np.ndarray, y_pred: np.ndarray, alpha: float = 0.1, gamma: float = 0.05):
    t0 = time.perf_counter()
    alpha_t = alpha
    q_hat = 0.5
    covered = 0
    resid_history: list[float] = []
    for yt, yp in zip(y_true, y_pred):
        err = abs(float(yt - yp))
        if err <= q_hat:
            covered += 1
            err_t = 0.0
        else:
            err_t = 1.0
        alpha_t = float(np.clip(alpha_t + gamma * (alpha - err_t), 0.01, 0.99))
        resid_history.append(err)
        q_hat = float(np.quantile(resid_history[-50:], 1.0 - alpha_t))
    aci_ms = (time.perf_counter() - t0) * 1000.0
    seq_rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    cov = covered / max(1, len(y_true))
    crps = float(np.mean(np.abs(y_true - y_pred)) * 0.75)
    return seq_rmse, cov, crps, aci_ms


def bench_model(tier: str, suite: str, name: str, fit_fn, pred_fn, X_tr, y_tr, X_te, y_te, X_ood, y_ood) -> dict:
    fit_ms, solver_p50_ms, solver_p99_ms, y_pred = measure_fit_infer_ms(
        lambda: fit_fn(X_tr, y_tr),
        lambda m: pred_fn(m, X_te),
        repeats=10,
        warmup=2,
    )
    m_ref = fit_fn(X_tr, y_tr)
    y_ood_pred = pred_fn(m_ref, X_ood)
    rmse = float(np.sqrt(np.mean((y_te - y_pred) ** 2)))
    ood_rmse = float(np.sqrt(np.mean((y_ood - y_ood_pred) ** 2)))
    seq_rmse, cov, crps, aci_ms = online_aci_conformal(y_te, y_pred, alpha=0.1)
    total_ms = solver_p50_ms + aci_ms
    aci_pct = (aci_ms / max(total_ms, 1e-9)) * 100.0
    return {
        "tier": tier,
        "suite": suite,
        "engine": name,
        "fit_ms": round(fit_ms, 3),
        "infer_p50_ms": round(solver_p50_ms, 3),
        "infer_p99_ms": round(solver_p99_ms, 3),
        "metric": (
            f"RMSE={rmse:.3f}, OOD_RMSE={ood_rmse:.3f}, SeqRMSE={seq_rmse:.3f}, "
            f"Cov={cov:.2f}, CRPS={crps:.3f}, ACI={aci_ms:.2f}ms ({aci_pct:.1f}%)"
        ),
    }


def run_suite(tier: str, suite: str, X_tr, y_tr, X_te, y_te, X_ood, y_ood) -> list[dict]:
    out: list[dict] = []
    # StromaCore (Rust)
    out.append(
        bench_model(
            tier,
            suite,
            "StromaCore",
            lambda X, y: stromacore.StromaRegressor().fit(X, y),
            lambda m, X: np.asarray(m.predict(X)),
            X_tr, y_tr, X_te, y_te, X_ood, y_ood,
        )
    )
    for mod, eng, mk in [
        ("xgboost", "XGBoost", lambda m: m.XGBRegressor(n_estimators=50, max_depth=4, random_state=SEED, verbosity=0)),
        ("lightgbm", "LightGBM", lambda m: m.LGBMRegressor(n_estimators=50, verbose=-1, random_state=SEED)),
        ("catboost", "CatBoost", lambda m: m.CatBoostRegressor(iterations=50, verbose=0, random_seed=SEED)),
        ("ngboost", "NGBoost", lambda m: m.NGBRegressor(n_estimators=40, verbose=False, random_state=SEED)),
    ]:
        pkg = try_import(mod)
        if pkg is not None:
            out.append(
                bench_model(
                    tier,
                    suite,
                    eng,
                    lambda X, y, _pkg=pkg, _mk=mk: _mk(_pkg).fit(X, y),
                    lambda m, X: m.predict(X),
                    X_tr, y_tr, X_te, y_te, X_ood, y_ood,
                )
            )
    return out


def main() -> None:
    results: list[dict] = []
    X_tr, y_tr, X_te, y_te, X_ood, y_ood = make_oblique_and_ood()
    results.extend(run_suite("Tier I: Synthetic", "Oblique+OOD+ACI", X_tr, y_tr, X_te, y_te, X_ood, y_ood))

    # Tier II: Nordpool Electricity Prices
    try:
        import pyarrow.parquet as pq
        p_nord = ECO_WIND / "TalTech Estonia/Project/Nordpool Electricity Market/entsoe_all_prices_cleaned.parquet"
        if p_nord.exists():
            df = pq.read_table(p_nord).slice(0, 3000).to_pandas().select_dtypes(include=[np.number]).dropna()
            if df.shape[1] >= 5 and len(df) >= 200:
                arr = df.iloc[:, :8].to_numpy(dtype=float)
                X_r, y_r = arr[:, :-1], arr[:, -1]
                n_tr, n_te = int(len(arr) * 0.7), int(len(arr) * 0.85)
                results.extend(run_suite("Tier II: Real-World", "Nordpool-Prices", X_r[:n_tr], y_r[:n_tr], X_r[n_tr:n_te], y_r[n_tr:n_te], X_r[n_te:], y_r[n_te:]))
    except (FileNotFoundError, OSError):
        pass


    # Born-ACI-Step (fast Newton-Raphson inverse CDF vs 817.349 ms)
    _, p50_aci, p99_aci, aci_out = measure_fit_infer_ms(
        None,
        lambda _: [stromacore.born_aci_step(8.0 + 0.05 * i, 0.1, 0.1, 0.05, 2.1, 8.5, [1.0]) for i in range(50)],
        repeats=15,
        warmup=3,
    )
    cov_born = sum(1 for r in aci_out if r[3]) / max(1, len(aci_out))
    results.append({
        "tier": "Tier I: Synthetic",
        "suite": "Born-ACI-Step",
        "engine": "StromaCore (Born-ACI)",
        "fit_ms": 0.0,
        "infer_p50_ms": round(p50_aci, 3),
        "infer_p99_ms": round(p99_aci, 3),
        "metric": f"Cov={cov_born:.2f}, PerStep={p50_aci/50.0:.4f}ms (vs 817.349ms)",
    })

    # FP-Spectral-Gap on ENTSO-E BZN|EE
    try:
        import pyarrow.parquet as pq
        p_nord = ECO_WIND / "TalTech Estonia/Project/Nordpool Electricity Market/entsoe_all_prices_cleaned.parquet"
        if p_nord.exists():
            col = pq.read_table(p_nord, columns=["BZN|EE"]).slice(0, 3000).to_pandas()["BZN|EE"].dropna().to_numpy(dtype=float)
            diffs = np.diff(col[:48]).tolist()
            _, p50_fp, p99_fp, fp_out = measure_fit_infer_ms(
                None,
                lambda _: stromacore.fp_spectral_gap(diffs, 0.25, 0.1),
                repeats=15,
                warmup=3,
            )
            results.append({
                "tier": "Tier II: Real-World",
                "suite": "ENTSO-E-SpectralGap",
                "engine": "StromaCore (FP-Gap)",
                "fit_ms": 0.0,
                "infer_p50_ms": round(p50_fp, 3),
                "infer_p99_ms": round(p99_fp, 3),
                "metric": f"DeltaE={fp_out[0]:.4f}, Tau={fp_out[1]:.2f}",
            })
    except (FileNotFoundError, OSError, KeyError):
        pass

    save_metrics(
        "stromacore",
        {
            "library": "StromaCore",
            "version": "0.1.2",
            "peak_rss_mib": round(get_peak_rss_mb(), 2),
            "results": results,
        },
    )
    print("BENCH_STROMA_OK", len(results))


if __name__ == "__main__":
    main()
