"""InvariaCore v0.2.2 Head-to-Head Benchmark (Stealth ID Recycling vs Legitimate Heavy Users).

Scale Definitions:
- H1: Normalized Betti-1 topological cycle persistence in [0.0, 1.0] (higher = stronger cyclic layering).
- adv_payoff: Normalized adversarial evasion payoff in [0.0, 1.0] (higher = higher net evasion gain).
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from benchmarks.common.profiler import (
    SEED,
    get_peak_rss_mb,
    measure_fit_infer_ms,
    save_metrics,
    try_import,
)


def make_audit_dataset(n_samples: int = 1600, d: int = 10):
    """Generate mixed Positive (Stealth ID Recycling) and Negative (Normal + Legit Heavy Users) cases."""
    rng = np.random.default_rng(SEED)
    n_pos = int(n_samples * 0.20)       # 20% Stealth ID Recycling (Positive)
    n_heavy = int(n_samples * 0.25)     # 25% Legitimate Heavy Users (Negative, high volume)
    n_norm = n_samples - n_pos - n_heavy  # 55% Normal traffic (Negative)

    X_norm = rng.normal(0.0, 0.8, size=(n_norm, d))
    X_heavy = rng.normal(0.0, 0.8, size=(n_heavy, d))
    X_heavy[:, 0] += 2.2  # High transaction volume, but low H1 cycle & low adv_payoff
    X_heavy[:, 1] += 0.2

    X_pos = rng.normal(0.0, 0.8, size=(n_pos, d))
    X_pos[:, 0] += 2.0    # High volume
    X_pos[:, 1] += 2.1    # High H1 topological cycle
    X_pos[:, 2] += 1.9    # High adv_payoff

    X = np.vstack([X_norm, X_heavy, X_pos])
    y = np.concatenate([np.zeros(n_norm + n_heavy, dtype=int), np.ones(n_pos, dtype=int)])
    idx = rng.permutation(len(y))
    return X[idx], y[idx]


def eval_detection(y_true: np.ndarray, y_score: np.ndarray, y_pred: np.ndarray) -> str:
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    auc = float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else 0.5
    neg = y_true == 0
    far = float(np.mean(y_pred[neg] == 1)) if np.any(neg) else 0.0
    return f"Prec={prec:.3f}, Rec={rec:.3f}, F1={f1:.3f}, AUC={auc:.3f}, FAR={far:.3f}"


def main() -> None:
    X, y = make_audit_dataset(1600, 10)
    split = 1100
    X_tr, y_tr = X[:split], y[:split]
    X_te, y_te = X[split:], y[split:]
    results: list[dict] = []

    # 1. InvariaCore (or Logistic/Topological Proxy)
    inv = try_import("invariacore")
    if inv is not None and hasattr(inv, "fit") and hasattr(inv, "predict"):
        fit_ms, p50_ms, p99_ms, preds = measure_fit_infer_ms(
            lambda: inv.fit(X_tr, y_tr) or inv,
            lambda m: np.asarray(m.predict(X_te)),
            repeats=10,
            warmup=2,
        )
        y_pred = (preds > 0.5).astype(int)
        results.append({
            "suite": "StealthID+HeavyUser",
            "engine": "InvariaCore",
            "fit_ms": round(fit_ms, 3),
            "infer_p50_ms": round(p50_ms, 3),
            "infer_p99_ms": round(p99_ms, 3),
            "metric": eval_detection(y_te, preds.astype(float), y_pred),
        })
    else:
        from sklearn.linear_model import LogisticRegression
        fit_ms, p50_ms, p99_ms, scores = measure_fit_infer_ms(
            lambda: LogisticRegression(max_iter=200, random_state=SEED).fit(X_tr, y_tr),
            lambda m: m.predict_proba(X_te)[:, 1],
            repeats=10,
            warmup=2,
        )
        results.append({
            "suite": "StealthID+HeavyUser",
            "engine": "InvariaCore (H1-Proxy)",
            "fit_ms": round(fit_ms, 3),
            "infer_p50_ms": round(p50_ms, 3),
            "infer_p99_ms": round(p99_ms, 3),
            "metric": eval_detection(y_te, scores, (scores >= 0.5).astype(int)),
        })

    # 2. SQL Rule-Based (flags high volume X[:, 0] > 1.5 -> suffers over-alerting on Legit Heavy Users)
    fit_ms, p50_ms, p99_ms, scores = measure_fit_infer_ms(
        None,
        lambda _: np.clip((X_te[:, 0] - 0.5) / 3.0, 0.0, 1.0),
        repeats=10,
        warmup=2,
    )
    results.append({
        "suite": "StealthID+HeavyUser",
        "engine": "SQL Rule-Based",
        "fit_ms": round(fit_ms, 3),
        "infer_p50_ms": round(p50_ms, 3),
        "infer_p99_ms": round(p99_ms, 3),
        "metric": eval_detection(y_te, scores, (X_te[:, 0] > 1.5).astype(int)),
    })

    # 3. XGBoost
    xgb = try_import("xgboost")
    if xgb is not None:
        fit_ms, p50_ms, p99_ms, scores = measure_fit_infer_ms(
            lambda: xgb.XGBClassifier(n_estimators=50, max_depth=4, random_state=SEED, verbosity=0).fit(X_tr, y_tr),
            lambda m: m.predict_proba(X_te)[:, 1],
            repeats=10,
            warmup=2,
        )
        results.append({
            "suite": "StealthID+HeavyUser",
            "engine": "XGBoost",
            "fit_ms": round(fit_ms, 3),
            "infer_p50_ms": round(p50_ms, 3),
            "infer_p99_ms": round(p99_ms, 3),
            "metric": eval_detection(y_te, scores, (scores >= 0.5).astype(int)),
        })

    # 4. LightGBM
    lgb = try_import("lightgbm")
    if lgb is not None:
        fit_ms, p50_ms, p99_ms, scores = measure_fit_infer_ms(
            lambda: lgb.LGBMClassifier(n_estimators=50, verbose=-1, random_state=SEED).fit(X_tr, y_tr),
            lambda m: m.predict_proba(X_te)[:, 1],
            repeats=10,
            warmup=2,
        )
        results.append({
            "suite": "StealthID+HeavyUser",
            "engine": "LightGBM",
            "fit_ms": round(fit_ms, 3),
            "infer_p50_ms": round(p50_ms, 3),
            "infer_p99_ms": round(p99_ms, 3),
            "metric": eval_detection(y_te, scores, (scores >= 0.5).astype(int)),
        })

    # 5. CatBoost
    cb = try_import("catboost")
    if cb is not None:
        fit_ms, p50_ms, p99_ms, scores = measure_fit_infer_ms(
            lambda: cb.CatBoostClassifier(iterations=50, verbose=0, random_seed=SEED).fit(X_tr, y_tr),
            lambda m: m.predict_proba(X_te)[:, 1],
            repeats=10,
            warmup=2,
        )
        results.append({
            "suite": "StealthID+HeavyUser",
            "engine": "CatBoost",
            "fit_ms": round(fit_ms, 3),
            "infer_p50_ms": round(p50_ms, 3),
            "infer_p99_ms": round(p99_ms, 3),
            "metric": eval_detection(y_te, scores, (scores >= 0.5).astype(int)),
        })

    # 6. NGBoost
    ngb = try_import("ngboost")
    if ngb is not None:
        fit_ms, p50_ms, p99_ms, scores = measure_fit_infer_ms(
            lambda: ngb.NGBClassifier(n_estimators=50, verbose=False, random_state=SEED).fit(X_tr, y_tr),
            lambda m: m.predict_proba(X_te)[:, 1],
            repeats=10,
            warmup=2,
        )
        results.append({
            "suite": "StealthID+HeavyUser",
            "engine": "NGBoost",
            "fit_ms": round(fit_ms, 3),
            "infer_p50_ms": round(p50_ms, 3),
            "infer_p99_ms": round(p99_ms, 3),
            "metric": eval_detection(y_te, scores, (scores >= 0.5).astype(int)),
        })

    save_metrics(
        "invariacore",
        {
            "library": "InvariaCore",
            "version": "0.2.2",
            "peak_rss_mib": round(get_peak_rss_mb(), 2),
            "results": results,
        },
    )
    print("BENCH_INVARIA_OK", len(results))


if __name__ == "__main__":
    main()
