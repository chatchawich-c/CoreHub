import json
import numpy as np
from pathlib import Path
from benchmarks.common.profiler import measure_fit_infer_ms, save_metrics

def dummy_data(n=1000, d=10):
    X = np.random.randn(n, d)
    y = X.sum(axis=1) + np.random.randn(n) * 0.1
    return X, y

def run_engine(name, fit_fn, infer_fn, has_fit=True):
    X_train, y_train = dummy_data()
    X_test, y_test = dummy_data(200, X_train.shape[1])
    if has_fit:
        fit_ms, _, _, _ = measure_fit_infer_ms(lambda: fit_fn(X_train, y_train), lambda: None)
    else:
        fit_ms = 0.0
    infer_ms, infer_p50_ms, infer_p99_ms, preds = measure_fit_infer_ms(lambda: None, lambda: infer_fn(X_test))
    # Compute RMSE as example metric
    rmse = float(np.sqrt(((preds - y_test) ** 2).mean()))
    return {
        "engine": name,
        "fit_ms": fit_ms,
        "infer_p50_ms": infer_p50_ms,
        "infer_p99_ms": infer_p99_ms,
        "metric": f"RMSE={rmse:.4f}"
    }

def main():
    results = []
    # AnemoCore engine (Python binding assumed installed in venv)
    try:
        import anemocore
        results.append(run_engine("AnemoCore", lambda X, y: anemocore.fit(X, y), lambda X: anemocore.predict(X), has_fit=True))
    except Exception:
        pass
    # LightGBM baseline
    try:
        import lightgbm as lgb
        def fit_lgb(X, y):
            model = lgb.LGBMRegressor()
            model.fit(X, y)
            return model
        def predict_lgb(model, X):
            return model.predict(X)
        model = None
        def fit_fn(X, y):
            nonlocal model
            model = fit_lgb(X, y)
        def infer_fn(X):
            return predict_lgb(model, X)
        results.append(run_engine("LightGBM", fit_fn, infer_fn, has_fit=True))
    except Exception:
        pass
    # NGBoost baseline
    try:
        from ngboost import NGBRegressor
        def fit_ngb(X, y):
            model = NGBRegressor()
            model.fit(X, y)
            return model
        def predict_ngb(model, X):
            return model.predict(X)
        model = None
        def fit_fn(X, y):
            nonlocal model
            model = fit_ngb(X, y)
        def infer_fn(X):
            return predict_ngb(model, X)
        results.append(run_engine("NGBoost", fit_fn, infer_fn, has_fit=True))
    except Exception:
        pass
    save_metrics("anemocore", results)

if __name__ == "__main__":
    main()
