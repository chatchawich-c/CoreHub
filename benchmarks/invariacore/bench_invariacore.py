import json
import numpy as np
from pathlib import Path
from benchmarks.common.profiler import measure_fit_infer_ms, save_metrics

# Synthetic multi-domain binary classification data
def generate_domain_data(domain, n=1000, d=10):
    # Different distributions per domain
    rng = np.random.default_rng(seed=42 + domain)
    X = rng.normal(loc=domain, scale=1.5, size=(n, d))
    # Binary label: sum of first two features + noise, threshold 0
    y = (X[:, 0] + X[:, 1] + rng.normal(scale=0.5, size=n) > 0).astype(int)
    return X, y

def compute_metrics(y_true, y_pred, y_score):
    from sklearn.metrics import roc_auc_score, f1_score
    auroc = float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else 0.0
    f1 = float(f1_score(y_true, y_pred))
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    tn = ((y_pred == 0) & (y_true == 0)).sum()
    far = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return auroc, f1, far

def run_engine(name, fit_fn, predict_fn, has_fit=True):
    results = []
    # Iterate over three domains (0,1,2)
    for domain in range(3):
        X_train, y_train = generate_domain_data(domain)
        X_test, y_test = generate_domain_data(domain, n=200)
        if has_fit:
            fit_ms, _, _, _ = measure_fit_infer_ms(lambda: fit_fn(X_train, y_train), lambda: None)
        else:
            fit_ms = 0.0
        # Inference returns (pred_labels, pred_scores)
        infer_ms, infer_p50_ms, infer_p99_ms, (pred_labels, pred_scores) = measure_fit_infer_ms(
            lambda: None,
            lambda: predict_fn(X_test)
        )
        auroc, f1, far = compute_metrics(y_test, pred_labels, pred_scores)
        results.append({
            "suite": f"domain_{domain}",
            "engine": name,
            "fit_ms": fit_ms,
            "infer_p50_ms": infer_p50_ms,
            "infer_p99_ms": infer_p99_ms,
            "metric": f"AUROC={auroc:.4f}, F1={f1:.4f}, FAR={far:.4f}"
        })
    return results

def main():
    all_results = []
    # Invariacore engine (Python binding assumed)
    try:
        import invariacore
        def fit_fn(X, y):
            invariacore.fit(X, y)
        def predict_fn(X):
            # Return (labels, scores)
            preds = invariacore.predict(X)
            scores = preds.astype(float)  # placeholder scores
            return preds, scores
        all_results.extend(run_engine("Invariacore", fit_fn, predict_fn, has_fit=True))
    except Exception:
        pass
    # Invariacore-DL engine
    try:
        import invariacore_dl
        def fit_fn(X, y):
            invariacore_dl.fit(X, y)
        def predict_fn(X):
            preds = invariacore_dl.predict(X)
            scores = preds.astype(float)
            return preds, scores
        all_results.extend(run_engine("Invariacore-DL", fit_fn, predict_fn, has_fit=True))
    except Exception:
        pass
    # XGBoost baseline
    try:
        import xgboost as xgb
        model = None
        def fit_fn(X, y):
            nonlocal model
            dtrain = xgb.DMatrix(X, label=y)
            model = xgb.train({"objective": "binary:logistic"}, dtrain, num_boost_round=20)
        def predict_fn(X):
            dtest = xgb.DMatrix(X)
            scores = model.predict(dtest)
            preds = (scores > 0.5).astype(int)
            return preds, scores
        all_results.extend(run_engine("XGBoost", fit_fn, predict_fn, has_fit=True))
    except Exception:
        pass
    # LightGBM baseline
    try:
        import lightgbm as lgb
        model = None
        def fit_fn(X, y):
            nonlocal model
            model = lgb.LGBMClassifier()
            model.fit(X, y)
        def predict_fn(X):
            probs = model.predict_proba(X)[:, 1]
            preds = (probs > 0.5).astype(int)
            return preds, probs
        all_results.extend(run_engine("LightGBM", fit_fn, predict_fn, has_fit=True))
    except Exception:
        pass
    # CatBoost baseline
    try:
        from catboost import CatBoostClassifier
        model = None
        def fit_fn(X, y):
            nonlocal model
            model = CatBoostClassifier(verbose=0)
            model.fit(X, y)
        def predict_fn(X):
            probs = model.predict_proba(X)[:, 1]
            preds = (probs > 0.5).astype(int)
            return preds, probs
        all_results.extend(run_engine("CatBoost", fit_fn, predict_fn, has_fit=True))
    except Exception:
        pass
    # NGBoost baseline
    try:
        from ngboost import NGBClassifier
        model = None
        def fit_fn(X, y):
            nonlocal model
            model = NGBClassifier()
            model.fit(X, y)
        def predict_fn(X):
            probs = model.predict_proba(X)[:, 1]
            preds = (probs > 0.5).astype(int)
            return preds, probs
        all_results.extend(run_engine("NGBoost", fit_fn, predict_fn, has_fit=True))
    except Exception:
        pass
    save_metrics("invariacore", all_results)

if __name__ == "__main__":
    main()
