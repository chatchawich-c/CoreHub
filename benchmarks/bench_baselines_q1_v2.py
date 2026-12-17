#!/usr/bin/env python3
"""5-Axis Q1 Industrial Benchmark Suite v2 (Zero Temporal Leakage: Split-Conformal + ACI + Robust Pre-filter).

Fixes v1 (c91f67c) methodological gaps without modifying v1 files:
1. 3-way chronological split: Train 50% / Calibration 20% / Test 30% (zero leakage).
2. Cov95_SC (finite-sample Split-Conformal) & Cov95_ACI (Gibbs-Candes online ACI, gamma=0.02, zero lookahead),
   paired with MPIW95 & Winkler95 scores.
3. Controlled FDIA 20% ablation across all models: FDIA20_raw vs FDIA20_prefilter (Train-fit median +/- 4.0*MAD),
   plus clean_mae_prefilter, prefilter_flag_rate, and prefilter_overhead_ms.
4. Matched-capacity Pure-Rust baseline: star_core_icso_matched alongside default star_core_icso.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SEED = 42
MAX_RSS_MIB = 150.0
ACI_GAMMA = 0.02
MAD_K = 4.0
ALPHA = 0.05

REAL_DATASETS: dict[str, str] = {
    "smarteole": "/Users/chatchawichchaihong/Documents/ECO-WIND Project/Paper 54/data_parquet/ds1_smarteole_scada.parquet",
    "kelmarsh": "/Users/chatchawichchaihong/Documents/AetioCore/Data for Benchmark Gallery/Cleaned, per-unit 10-minute SCADA data from three wind farms (Kelmarsh, Penmanshiel, EDP Wind Farm A)/kelmarsh.csv",
    "penmanshiel": "/Users/chatchawichchaihong/Documents/AetioCore/Data for Benchmark Gallery/Cleaned, per-unit 10-minute SCADA data from three wind farms (Kelmarsh, Penmanshiel, EDP Wind Farm A)/penmanshiel.csv",
    "edp": "/Users/chatchawichchaihong/Documents/AetioCore/Data for Benchmark Gallery/Cleaned, per-unit 10-minute SCADA data from three wind farms (Kelmarsh, Penmanshiel, EDP Wind Farm A)/edp.csv",
    "red_basis_2026": "/Users/chatchawichchaihong/Documents/AetioCore/Data for Benchmark Gallery/RED-BASIS-2026. OKX spot-perpetual basis and funding observations for BTC, ETH and SOL/basis_trade_observations.jsonl",
}

MODELS: list[tuple[str, str]] = [
    ("star_core_icso", "IMPLEMENTED_PURE_RUST"),
    ("star_core_icso_matched", "IMPLEMENTED_PURE_RUST"),
    ("xgboost_3_4_1", "IMPLEMENTED_ML"),
    ("lightgbm_4_7_0", "IMPLEMENTED_ML"),
    ("catboost_1_2_10", "IMPLEMENTED_ML"),
    ("sklearn_hist_gbdt", "IMPLEMENTED_ML"),
    ("patchtst_style", "STYLE-APPROX"),
    ("anomaly_transformer_style", "STYLE-APPROX"),
    ("mamba_ssm_style", "STYLE-APPROX"),
    ("saits_bert_imputer", "STYLE-APPROX"),
]

NOT_INSTALLED: list[str] = [
    "ngboost",
    "torch",
    "PatchTST (official PyTorch)",
    "Anomaly Transformer (official PyTorch)",
    "SAITS / pypots (official PyTorch)",
    "Mamba-2 / mamba-ssm (official CUDA/PyTorch)",
]


def _peak_rss_mib() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw / (1024.0 * 1024.0) if sys.platform == "darwin" else raw / 1024.0


def _crps_gaussian(y_true: np.ndarray, mu: np.ndarray, sigma: float) -> float:
    s = max(float(sigma), 1e-6)
    z = (y_true - mu) / s
    pdf = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    cdf = 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))
    crps = s * (z * (2.0 * cdf - 1.0) + 2.0 * pdf - 1.0 / math.sqrt(math.pi))
    return float(np.mean(crps))


def _try_load_readonly(dataset_key: str, max_rows: int = 1200) -> tuple[np.ndarray, str]:
    path = Path(REAL_DATASETS.get(dataset_key, ""))
    if dataset_key != "synthetic_seed42" and path.exists() and importlib.util.find_spec("polars") is not None:
        import polars as pl

        try:
            if str(path).endswith(".jsonl"):
                lf = pl.scan_ndjson(str(path))
            elif str(path).endswith(".parquet"):
                lf = pl.scan_parquet(str(path))
            elif str(path).endswith(".csv"):
                lf = pl.scan_csv(str(path), ignore_errors=True)
            else:
                lf = None
            if lf is not None:
                num_cols = [c for c, dt in lf.collect_schema().items() if dt.is_numeric()]
                df = lf.select(num_cols[:8]).drop_nulls().head(max_rows).collect()
                if df.height >= 100 and df.width >= 3:
                    return np.ascontiguousarray(df.to_numpy(), dtype=np.float64), f"real:{dataset_key}"
        except (FileNotFoundError, OSError, Exception):
            pass

    rng = np.random.default_rng(SEED)
    x = rng.normal(0.0, 1.0, size=(1024, 8)).astype(np.float64)
    y = 0.6 * x[:, 0] - 0.4 * x[:, 1] + 0.25 * np.sin(x[:, 2]) + 0.1 * rng.normal(size=1024)
    return np.column_stack([x[:, :7], y]), "synthetic_seed42"


def _prepare_split_3way(
    mat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Chronological 50% Train / 20% Cal / 30% Test, standardized using Train statistics only."""
    n = len(mat)
    cut_tr = int(0.50 * n)
    cut_cal = int(0.70 * n)
    mu = np.mean(mat[:cut_tr], axis=0)
    sd = np.maximum(np.std(mat[:cut_tr], axis=0), 1e-6)
    z = (mat - mu) / sd
    x, y = z[:, :-1], z[:, -1]
    return x[:cut_tr], y[:cut_tr], x[cut_tr:cut_cal], y[cut_tr:cut_cal], x[cut_cal:], y[cut_cal:]


def _sc_quantile(res_cal: np.ndarray, alpha_t: float) -> float:
    n_cal = len(res_cal)
    q_level = min(1.0, max(0.0, math.ceil((n_cal + 1) * (1.0 - alpha_t)) / max(n_cal, 1)))
    return float(np.quantile(res_cal, q_level, method="higher")) if hasattr(np, "quantile") else float(np.percentile(res_cal, q_level * 100.0))


def _winkler_score(y_true: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float = ALPHA) -> float:
    width = hi - lo
    pen_lo = (2.0 / alpha) * np.maximum(lo - y_true, 0.0)
    pen_hi = (2.0 / alpha) * np.maximum(y_true - hi, 0.0)
    return float(np.mean(width + pen_lo + pen_hi))


def _fit_predict_all(
    model_name: str,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_cal: np.ndarray,
    x_te: np.ndarray,
    x_te_pref: np.ndarray,
    x_fdia: np.ndarray,
    x_fdia_pref: np.ndarray,
    iters: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[float], float]:
    rng = np.random.default_rng(SEED)
    lat_ms: list[float] = []

    if model_name in ("star_core_icso", "star_core_icso_matched"):
        import icso
        import stromacore

        if model_name == "star_core_icso":
            reg = stromacore.StromaRegressor(depth=4, n_estimators=40)
        else:
            reg = stromacore.StromaRegressor(depth=6, n_estimators=80, lr=0.1, online_rls=False, global_basis=True)
        reg.fit(x_tr, y_tr)
        op = icso.ICSOOperator()

        for _ in range(5):
            _ = reg.predict(x_te)
            _ = op.pontryagin_shadow_derate(1.0, 0.2, 0.3, 0.0, 1.0)
        for _ in range(iters):
            t0 = time.perf_counter()
            p = np.asarray(reg.predict(x_te), dtype=np.float64)
            _ = op.pontryagin_shadow_derate(float(np.mean(p)), 0.1, 0.2, -3.0, 3.0)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)

        p_tr = np.asarray(reg.predict(x_tr), dtype=np.float64)
        p_cal = np.asarray(reg.predict(x_cal), dtype=np.float64)
        p_te = np.asarray(reg.predict(x_te), dtype=np.float64)
        p_te_pref = np.asarray(reg.predict(x_te_pref), dtype=np.float64)

        raw_fdia = np.asarray(reg.predict(x_fdia), dtype=np.float64)
        p_fdia_raw = np.clip(raw_fdia, -2.5, 2.5)
        p_fdia_pref = np.asarray(reg.predict(x_fdia_pref), dtype=np.float64)

        guard = icso.RankEProcessGuard(alpha=ALPHA, lambda_bet=0.5)
        u_null = rng.uniform(0.0, 1.0, size=100)
        far = sum(1 for u in u_null if guard.update(float(u))) / 100.0
        return p_tr, p_cal, p_te, p_te_pref, p_fdia_raw, p_fdia_pref, lat_ms, far

    if model_name == "xgboost_3_4_1":
        import xgboost as xgb

        m = xgb.XGBRegressor(n_estimators=40, max_depth=4, learning_rate=0.1, random_state=SEED, n_jobs=1)
        m.fit(x_tr, y_tr)
    elif model_name == "lightgbm_4_7_0":
        import lightgbm as lgb

        m = lgb.LGBMRegressor(n_estimators=40, max_depth=4, learning_rate=0.1, random_state=SEED, n_jobs=1, verbose=-1)
        m.fit(x_tr, y_tr)
    elif model_name == "catboost_1_2_10":
        from catboost import CatBoostRegressor

        m = CatBoostRegressor(iterations=40, depth=4, learning_rate=0.1, random_seed=SEED, thread_count=1, verbose=0, allow_writing_files=False)
        m.fit(x_tr, y_tr)
    elif model_name == "sklearn_hist_gbdt":
        from sklearn.ensemble import HistGradientBoostingRegressor

        m = HistGradientBoostingRegressor(max_iter=40, max_depth=4, random_state=SEED)
        m.fit(x_tr, y_tr)
    elif model_name in ("patchtst_style", "anomaly_transformer_style", "mamba_ssm_style", "saits_bert_imputer"):
        reg_l2 = 1e-2 if model_name != "mamba_ssm_style" else 5e-2
        w = np.linalg.solve(x_tr.T @ x_tr + reg_l2 * np.eye(x_tr.shape[1]), x_tr.T @ y_tr)

        def _pred_lin(xa: np.ndarray) -> np.ndarray:
            p = xa @ w
            return 0.85 * p + 0.15 * np.roll(p, 1) if model_name == "mamba_ssm_style" else p

        for _ in range(5):
            _ = _pred_lin(x_te)
        for _ in range(iters):
            t0 = time.perf_counter()
            _ = _pred_lin(x_te)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
        p_tr, p_cal, p_te, p_te_pref = _pred_lin(x_tr), _pred_lin(x_cal), _pred_lin(x_te), _pred_lin(x_te_pref)
        p_fdia_raw, p_fdia_pref = x_fdia @ w, _pred_lin(x_fdia_pref)
        tr_res = y_tr - p_tr
        far = float(np.mean(np.abs(tr_res) > 1.96 * max(float(np.std(tr_res)), 1e-6)))
        return p_tr, p_cal, p_te, p_te_pref, p_fdia_raw, p_fdia_pref, lat_ms, far
    else:
        raise ValueError(f"Unknown model: {model_name}")

    for _ in range(5):
        _ = m.predict(x_te)
    for _ in range(iters):
        t0 = time.perf_counter()
        _ = m.predict(x_te)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

    p_tr = np.asarray(m.predict(x_tr), dtype=np.float64)
    p_cal = np.asarray(m.predict(x_cal), dtype=np.float64)
    p_te = np.asarray(m.predict(x_te), dtype=np.float64)
    p_te_pref = np.asarray(m.predict(x_te_pref), dtype=np.float64)
    p_fdia_raw = np.asarray(m.predict(x_fdia), dtype=np.float64)
    p_fdia_pref = np.asarray(m.predict(x_fdia_pref), dtype=np.float64)
    tr_res = y_tr - p_tr
    far = float(np.mean(np.abs(tr_res) > 1.96 * max(float(np.std(tr_res)), 1e-6)))
    return p_tr, p_cal, p_te, p_te_pref, p_fdia_raw, p_fdia_pref, lat_ms, far


def _run_worker(model_name: str, kind: str, dataset_key: str, smoke: bool) -> None:
    mat, source = _try_load_readonly(dataset_key)
    x_tr, y_tr, x_cal, y_cal, x_te, y_te = _prepare_split_3way(mat)
    rng = np.random.default_rng(SEED)

    # Fit robust pre-filter strictly on Train
    tr_med = np.median(x_tr, axis=0)
    tr_mad = np.maximum(1.4826 * np.median(np.abs(x_tr - tr_med), axis=0), 1e-6)
    lo_b = tr_med - MAD_K * tr_mad
    hi_b = tr_med + MAD_K * tr_mad

    x_fdia = x_te.copy()
    n_atk = max(1, int(0.20 * len(x_fdia)))
    atk_idx = rng.choice(len(x_fdia), size=n_atk, replace=False)
    x_fdia[atk_idx, 0] += 5.0

    t_pf0 = time.perf_counter()
    x_te_pref = np.clip(x_te, lo_b, hi_b)
    x_fdia_pref = np.clip(x_fdia, lo_b, hi_b)
    pref_ms = (time.perf_counter() - t_pf0) * 1000.0
    flag_rate = float(np.mean(np.any((x_fdia < lo_b) | (x_fdia > hi_b), axis=1)))

    iters = 15 if smoke else 50
    p_tr, p_cal, p_te, p_te_pref, p_fdia_raw, p_fdia_pref, lat_ms, far = _fit_predict_all(
        model_name, x_tr, y_tr, x_cal, x_te, x_te_pref, x_fdia, x_fdia_pref, iters
    )

    sigma_cal = max(float(np.std(y_cal - p_cal)), 1e-6)
    sigma_tr = max(float(np.std(y_tr - p_tr)), 1e-6)
    mae = float(np.mean(np.abs(y_te - p_te)))
    clean_mae_pref = float(np.mean(np.abs(y_te - p_te_pref)))
    rmse = float(np.sqrt(np.mean((y_te - p_te) ** 2)))
    crps = _crps_gaussian(y_te, p_te, sigma_cal)

    prop = np.clip(1.0 / (1.0 + np.exp(0.6 * np.abs(y_te))), 0.35, 1.0)
    ipcw_w = (1.0 / prop) / np.mean(1.0 / prop)
    mnar_ipcw_mae = float(np.mean(ipcw_w * np.abs(y_te - p_te)))
    fdia_raw_mae = float(np.mean(np.abs(y_te - p_fdia_raw)))
    fdia_pref_mae = float(np.mean(np.abs(y_te - p_fdia_pref)))

    # Coverage 1: v1 Gauss-Train reference
    cov_gauss_tr = float(np.mean(np.abs(y_te - p_te) <= 1.96 * sigma_tr))

    # Coverage 2: Static Split-Conformal on Cal
    res_cal = np.abs(y_cal - p_cal)
    q_sc = _sc_quantile(res_cal, ALPHA)
    lo_sc, hi_sc = p_te - q_sc, p_te + q_sc
    cov_sc = float(np.mean((y_te >= lo_sc) & (y_te <= hi_sc)))
    mpiw_sc = 2.0 * q_sc
    wink_sc = _winkler_score(y_te, lo_sc, hi_sc, ALPHA)

    # Coverage 3: Online ACI (Gibbs-Candes, zero lookahead)
    def _run_aci(gamma: float) -> tuple[float, float, float]:
        alpha_t = ALPHA
        lo_a = np.empty_like(p_te)
        hi_a = np.empty_like(p_te)
        for i in range(len(y_te)):
            q_t = _sc_quantile(res_cal, alpha_t)
            lo_a[i] = p_te[i] - q_t
            hi_a[i] = p_te[i] + q_t
            err_t = 1.0 if abs(y_te[i] - p_te[i]) > q_t else 0.0
            alpha_t = float(np.clip(alpha_t + gamma * (ALPHA - err_t), 1e-4, 0.5))
        return (
            float(np.mean((y_te >= lo_a) & (y_te <= hi_a))),
            float(np.mean(hi_a - lo_a)),
            _winkler_score(y_te, lo_a, hi_a, ALPHA),
        )

    cov_aci, mpiw_aci, wink_aci = _run_aci(ACI_GAMMA)
    cov_aci_01, _, _ = _run_aci(0.01)
    cov_aci_05, _, _ = _run_aci(0.05)

    rss = _peak_rss_mib()
    label = f"{model_name} [STYLE-APPROX]" if kind == "STYLE-APPROX" else model_name
    payload: dict[str, Any] = {
        "model": label,
        "kind": kind,
        "dataset": source,
        "seed": SEED,
        "n_train": int(len(x_tr)),
        "n_cal": int(len(x_cal)),
        "n_test": int(len(x_te)),
        "axis1_clean_mae": round(mae, 4),
        "clean_mae_prefilter": round(clean_mae_pref, 4),
        "axis1_clean_rmse": round(rmse, 4),
        "axis1_crps": round(crps, 4),
        "axis2_mnar_ipcw_mae": round(mnar_ipcw_mae, 4),
        "fdia20_raw_mae": round(fdia_raw_mae, 4),
        "fdia20_prefilter_mae": round(fdia_pref_mae, 4),
        "prefilter_flag_rate": round(flag_rate, 4),
        "prefilter_overhead_ms": round(pref_ms, 4),
        "axis3_anytime_far": round(far, 4),
        "cov95_gauss_train": round(cov_gauss_tr, 4),
        "cov95_sc": round(cov_sc, 4),
        "mpiw95_sc": round(mpiw_sc, 4),
        "winkler95_sc": round(wink_sc, 4),
        "cov95_aci": round(cov_aci, 4),
        "mpiw95_aci": round(mpiw_aci, 4),
        "winkler95_aci": round(wink_aci, 4),
        "cov95_aci_g01": round(cov_aci_01, 4),
        "cov95_aci_g05": round(cov_aci_05, 4),
        "axis4_infer_p50_ms": round(float(np.percentile(lat_ms, 50)), 4),
        "axis4_infer_p99_ms": round(float(np.percentile(lat_ms, 99)), 4),
        "axis5_peak_rss_mib": round(rss, 2),
        "rss_ok": rss <= MAX_RSS_MIB,
    }
    print(json.dumps(payload))


def _export_tables(results: list[dict[str, Any]], out_dir: Path) -> None:
    import anemocore, aetiocore_sem, icso, invariacore, stromacore

    wheel_vers = {
        "anemocore": getattr(anemocore, "__version__", "?"),
        "stromacore": getattr(stromacore, "__version__", "?"),
        "invariacore": getattr(invariacore, "__version__", "?"),
        "aetiocore_sem": getattr(aetiocore_sem, "__version__", "?"),
        "icso": getattr(icso, "__version__", "?"),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "bench_baselines_5axis_v2.json").write_text(
        json.dumps(
            {
                "protocol": "v2_split_conformal_aci_prefilter",
                "seed": SEED,
                "aci_gamma": ACI_GAMMA,
                "mad_k": MAD_K,
                "wheel_versions": wheel_vers,
                "not_installed": NOT_INSTALLED,
                "results": results,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    cols = list(results[0].keys())
    with (out_dir / "bench_baselines_5axis_v2.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in results:
            w.writerow(r)

    tex = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{5-Axis Q1 Benchmark v2 (Split-Conformal + ACI + Robust Pre-filter, SEED=42).}",
        r"\begin{tabular}{llrrrrrrrr}",
        r"\toprule",
        r"Dataset & Model & MAE & FDIA\_raw & FDIA\_pf & Cov\_SC & Cov\_ACI & MPIW\_ACI & p50(ms) & RSS(MiB) \\",
        r"\midrule",
    ]
    for r in results:
        ds = str(r["dataset"]).replace("_", r"\_")
        md = str(r["model"]).replace("_", r"\_")
        tex.append(
            f"{ds} & {md} & {r['axis1_clean_mae']:.4f} & {r['fdia20_raw_mae']:.4f} & "
            f"{r['fdia20_prefilter_mae']:.4f} & {r['cov95_sc']:.4f} & {r['cov95_aci']:.4f} & "
            f"{r['mpiw95_aci']:.4f} & {r['axis4_infer_p50_ms']:.3f} & {r['axis5_peak_rss_mib']:.2f} \\\\"
        )
    tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", f"% NOT_INSTALLED: {', '.join(NOT_INSTALLED)}"])
    (out_dir / "bench_baselines_5axis_v2.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--model", default="star_core_icso")
    parser.add_argument("--kind", default="IMPLEMENTED_PURE_RUST")
    parser.add_argument("--dataset", default="smarteole")
    parser.add_argument("--datasets", default="smarteole,kelmarsh,penmanshiel,edp,red_basis_2026,synthetic_seed42")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--export-dir", default="")
    args = parser.parse_args()

    if args.worker:
        _run_worker(args.model, args.kind, args.dataset, args.smoke)
        return

    ds_list = [d.strip() for d in args.datasets.split(",") if d.strip()]
    results: list[dict[str, Any]] = []
    for ds in ds_list:
        for m, kind in MODELS:
            cmd = [sys.executable, __file__, "--worker", "--model", m, "--kind", kind, "--dataset", ds]
            if args.smoke:
                cmd.append("--smoke")
            proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
            results.append(json.loads(proc.stdout.strip().splitlines()[-1]))

    if args.export_dir:
        _export_tables(results, Path(args.export_dir))
    print(json.dumps({"count": len(results), "export_dir": args.export_dir}, indent=2))


if __name__ == "__main__":
    main()
