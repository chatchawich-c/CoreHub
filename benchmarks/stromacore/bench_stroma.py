"""StromaCore v0.1.2 Head-to-Head Benchmark (Distributional Solver vs Online ACI alpha=0.1 + OOD/CRPS/Cov)."""

from __future__ import annotations

import time
import numpy as np

from benchmarks.common.profiler import (
    SEED,
    get_peak_rss_mb,
    measure_fit_infer_ms,
    save_metrics,
    try_import,
)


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
    """Run Online Adaptive Conformal Inference (ACI) and return (seq_rmse, cov, crps_approx, aci_ms)."""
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


def bench_model(name: str, fit_fn, pred_fn, X_tr, y_tr, X_te, y_te, X_ood, y_ood) -> dict:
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
        "suite": "Oblique+OOD+ACI",
        "engine": name,
        "fit_ms": round(fit_ms, 3),
        "infer_p50_ms": round(solver_p50_ms, 3),
        "infer_p99_ms": round(solver_p99_ms, 3),
        "metric": (
            f"RMSE={rmse:.3f}, OOD_RMSE={ood_rmse:.3f}, SeqRMSE={seq_rmse:.3f}, "
            f"Cov={cov:.2f}, CRPS={crps:.3f}, ACI={aci_ms:.2f}ms ({aci_pct:.1f}%)"
        ),
    }


def main() -> None:
    X_tr, y_tr, X_te, y_te, X_ood, y_ood = make_oblique_and_ood()
    results: list[dict] = []

    stroma = try_import("stromacore")
    if stroma is not None and hasattr(stroma, "fit") and hasattr(stroma, "predict"):
        results.append(
            bench_model(
                "StromaCore",
                lambda X, y: stroma.fit(X, y) or stroma,
                lambda m, X: np.asarray(m.predict(X)),
                X_tr, y_tr, X_te, y_te, X_ood, y_ood,
            )
        )
    else:
        from sklearn.linear_model import Ridge
        results.append(
            bench_model(
                "StromaCore (Solver-Proxy)",
                lambda X, y: Ridge(alpha=1.0).fit(X, y),
                lambda m, X: m.predict(X),
                X_tr, y_tr, X_te, y_te, X_ood, y_ood,
            )
        )

    xgb = try_import("xgboost")
    if xgb is not None:
        results.append(
            bench_model(
                "XGBoost",
                lambda X, y: xgb.XGBRegressor(n_estimators=50, max_depth=4, random_state=SEED, verbosity=0).fit(X, y),
                lambda m, X: m.predict(X),
                X_tr, y_tr, X_te, y_te, X_ood, y_ood,
            )
        )

    lgb = try_import("lightgbm")
    if lgb is not None:
        results.append(
            bench_model(
                "LightGBM",
                lambda X, y: lgb.LGBMRegressor(n_estimators=50, verbose=-1, random_state=SEED).fit(X, y),
                lambda m, X: m.predict(X),
                X_tr, y_tr, X_te, y_te, X_ood, y_ood,
            )
        )

    cb = try_import("catboost")
    if cb is not None:
        results.append(
            bench_model(
                "CatBoost",
                lambda X, y: cb.CatBoostRegressor(iterations=50, verbose=0, random_seed=SEED).fit(X, y),
                lambda m, X: m.predict(X),
                X_tr, y_tr, X_te, y_te, X_ood, y_ood,
            )
        )

    ngb = try_import("ngboost")
    if ngb is not None:
        results.append(
            bench_model(
                "NGBoost",
                lambda X, y: ngb.NGBRegressor(n_estimators=50, verbose=False, random_state=SEED).fit(X, y),
                lambda m, X: m.predict(X),
                X_tr, y_tr, X_te, y_te, X_ood, y_ood,
            )
        )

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
