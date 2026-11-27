import json
import numpy as np
from pathlib import Path
from benchmarks.common.profiler import measure_fit_infer_ms, save_metrics

# Synthetic causal data generation
def generate_causal_data(n=1000, d=5):
    # Simple linear causal model: y = 2*X0 + 3*X1 + noise
    X = np.random.randn(n, d)
    y = 2 * X[:, 0] + 3 * X[:, 1] + np.random.randn(n) * 0.1
    return X, y

def intervention_rmse(y_true, y_pred):
    return float(np.sqrt(((y_true - y_pred) ** 2).mean()))

def run_engine(name, fit_fn, predict_fn, has_fit=True):
    # Train data
    X_train, y_train = generate_causal_data()
    # Test data (before intervention)
    X_test, y_test = generate_causal_data(200, X_train.shape[1])
    if has_fit:
        # Measure fit time only
        fit_ms, _, _, _ = measure_fit_infer_ms(lambda: fit_fn(X_train, y_train), lambda: None)
    else:
        fit_ms = 0.0
    # Apply intervention do(LX): multiply first feature by 2
    X_int = X_test.copy()
    X_int[:, 0] *= 2.0
    # Ground‑truth under intervention
    y_int = 2 * X_int[:, 0] + 3 * X_int[:, 1] + np.random.randn(len(X_int)) * 0.1
    # Measure inference time on intervened data
    infer_ms, infer_p50_ms, infer_p99_ms, y_pred = measure_fit_infer_ms(
        lambda: None,
        lambda: predict_fn(X_int)
    )
    rmse = intervention_rmse(y_int, y_pred)
    return {
        "engine": name,
        "fit_ms": fit_ms,
        "infer_p50_ms": infer_p50_ms,
        "infer_p99_ms": infer_p99_ms,
        "metric": f"Intervention_RMSE={rmse:.4f}"
    }

def main():
    results = []
    # aetiocore-sem engine (Python binding assumed)
    try:
        import aetiocore_sem as aeco
        def fit_fn(X, y):
            aeco.fit(X, y)
        def predict_fn(X):
            return aeco.predict(X)
        results.append(run_engine("aetiocore-sem", fit_fn, predict_fn, has_fit=True))
    except Exception:
        pass
    # aetiocore-sem-dl engine (deep‑learning variant)
    try:
        import aetiocore_sem_dl as aeco_dl
        def fit_fn(X, y):
            aeco_dl.fit(X, y)
        def predict_fn(X):
            return aeco_dl.predict(X)
        results.append(run_engine("aetiocore-sem-dl", fit_fn, predict_fn, has_fit=True))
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
    save_metrics("aetiocore", results)

if __name__ == "__main__":
    main()
