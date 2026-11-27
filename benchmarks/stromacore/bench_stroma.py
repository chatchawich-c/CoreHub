import json
import numpy as np
from pathlib import Path
from benchmarks.common.profiler import measure_fit_infer_ms, save_metrics

# Synthetic tabular data generation
def generate_tabular_data(n=1000, d=10):
    X = np.random.randn(n, d)
    y = X @ np.random.randn(d) + np.random.randn(n) * 0.1
    return X, y

# Out-of-distribution generator (shift first feature distribution)
def generate_ood_data(n=200, d=10):
    X = np.random.randn(n, d)
    X[:, 0] = np.random.laplace(loc=3.0, scale=1.0, size=n)  # heavy‑tailed shift
    y = X @ np.random.randn(d) + np.random.randn(n) * 0.1
    return X, y

# Distributional uncertainty helpers (CRPS & Covariance approximation)
def compute_crps(y_true, pred_samples):
    # Simple empirical CRPS using sample predictions
    diff = pred_samples - y_true[:, None]
    return float(np.mean(np.abs(diff)))

def compute_covariance(y_true, pred_samples):
    # Covariance between true and mean prediction
    mean_pred = pred_samples.mean(axis=1)
    return float(np.cov(y_true, mean_pred)[0, 1])

def run_engine(name, fit_fn, predict_fn, has_fit=True):
    # In‑distribution training data
    X_train, y_train = generate_tabular_data()
    # In‑distribution test data
    X_test, y_test = generate_tabular_data(200, X_train.shape[1])
    # OOD test data
    X_ood, y_ood = generate_ood_data(200, X_train.shape[1])

    if has_fit:
        fit_ms, _, _, _ = measure_fit_infer_ms(lambda: fit_fn(X_train, y_train), lambda: None)
    else:
        fit_ms = 0.0

    # In‑distribution inference (single prediction)
    infer_ms, infer_p50_ms, infer_p99_ms, y_pred = measure_fit_infer_ms(
        lambda: None,
        lambda: predict_fn(X_test)
    )
    rmse = float(np.sqrt(((y_pred - y_test) ** 2).mean()))

    # OOD inference (single prediction)
    _, _, _, y_pred_ood = measure_fit_infer_ms(
        lambda: None,
        lambda: predict_fn(X_ood)
    )
    ood_rmse = float(np.sqrt(((y_pred_ood - y_ood) ** 2).mean()))

    # Distributional uncertainty: generate multiple stochastic predictions
    pred_samples = []
    for _ in range(20):
        samples = predict_fn(X_test)
        pred_samples.append(samples)
    pred_samples = np.stack(pred_samples, axis=1)  # shape (n, samples)
    crps = compute_crps(y_test, pred_samples)
    cov = compute_covariance(y_test, pred_samples)

    metric_str = (
        f"RMSE={rmse:.4f}, OOD_RMSE={ood_rmse:.4f}, CRPS={crps:.4f}, Cov={cov:.4f}"
    )
    return {
        "engine": name,
        "fit_ms": fit_ms,
        "infer_p50_ms": infer_p50_ms,
        "infer_p99_ms": infer_p99_ms,
        "metric": metric_str,
    }

def main():
    results = []
    # StromaCore engine (assumed Python binding)
    try:
        import stromacore
        def fit_fn(X, y):
            stromacore.fit(X, y)
        def predict_fn(X):
            return stromacore.predict(X)
        results.append(run_engine("StromaCore", fit_fn, predict_fn, has_fit=True))
    except Exception:
        pass
    # XGBoost baseline
    try:
        import xgboost as xgb
        model = None
        def fit_fn(X, y):
            nonlocal model
            dtrain = xgb.DMatrix(X, label=y)
            model = xgb.train({"objective": "reg:squarederror"}, dtrain, num_boost_round=20)
        def predict_fn(X):
            dtest = xgb.DMatrix(X)
            return model.predict(dtest)
        results.append(run_engine("XGBoost", fit_fn, predict_fn, has_fit=True))
    except Exception:
        pass
    # LightGBM baseline
    try:
        import lightgbm as lgb
        model = None
        def fit_fn(X, y):
            nonlocal model
            model = lgb.LGBMRegressor()
            model.fit(X, y)
        def predict_fn(X):
            return model.predict(X)
        results.append(run_engine("LightGBM", fit_fn, predict_fn, has_fit=True))
    except Exception:
        pass
    # CatBoost baseline
    try:
        from catboost import CatBoostRegressor
        model = None
        def fit_fn(X, y):
            nonlocal model
            model = CatBoostRegressor(verbose=0)
            model.fit(X, y)
        def predict_fn(X):
            return model.predict(X)
        results.append(run_engine("CatBoost", fit_fn, predict_fn, has_fit=True))
    except Exception:
        pass
    # NGBoost baseline (regression)
    try:
        from ngboost import NGBRegressor
        model = None
        def fit_fn(X, y):
            nonlocal model
            model = NGBRegressor()
            model.fit(X, y)
        def predict_fn(X):
            return model.predict(X)
        results.append(run_engine("NGBoost", fit_fn, predict_fn, has_fit=True))
    except Exception:
        pass
    save_metrics("stromacore", results)

if __name__ == "__main__":
    main()
