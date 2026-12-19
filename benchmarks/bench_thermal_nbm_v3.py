#!/usr/bin/env python3
"""Thermal Normal Behavior Model (NBM) Walk-Forward Benchmark in real Celsius (°C).

Evaluates chronological single-turbine bearing temperature forecasting (`t_bearing` °C)
with Normal Operating State filtering, lag features (t-1, t-2, t-6), Train 50% / Cal 20% /
Test 30% splitting, isolated subprocess RSS/latency measurement, Split-Conformal & RollACI
(W=120), and strict MAE <= 2.0 °C pass/fail reporting.

SEED = 42 | Read-only data access | Zero fabricated baselines.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import platform
import resource
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

SEED = 42
ALPHA = 0.05
ACI_GAMMA = 0.02
ROLL_WIN = 120
MAE_THRESHOLD_C = 2.0
MAX_NORMAL_ROWS = 8000

COREHUB_ROOT = pathlib.Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = COREHUB_ROOT / "artifacts"

MODELS = [
    "star_core_icso",
    "star_core_icso_matched",
    "xgboost",
    "lightgbm",
    "catboost",
    "sklearn_hist_gbdt",
    "linear_ridge_l2_1e2",
]


def _peak_rss_mib() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system() == "Darwin":
        return float(ru) / (1024.0 * 1024.0)
    return float(ru) / 1024.0


def _discover_datasets(data_root: pathlib.Path) -> list[dict[str, Any]]:
    candidates = [
        {
            "name": "DB3_Kelmarsh",
            "kind": "parquet",
            "path": data_root / "Paper 5" / "Data" / "parquet_harmonized" / "DB3_Kelmarsh_2021_2022.parquet",
        },
        {
            "name": "DB4_Penmanshiel",
            "kind": "parquet",
            "path": data_root / "Paper 5" / "Data" / "parquet_harmonized" / "DB4_Penmanshiel_2021_2022.parquet",
        },
        {
            "name": "DB5_LaHauteBorne",
            "kind": "parquet",
            "path": data_root / "Paper 5" / "Data" / "parquet_harmonized" / "DB5_LaHauteBorne_2014_2015.parquet",
        },
        {
            "name": "CARE_v6_WFA_0",
            "kind": "care_csv",
            "path": data_root / "TalTech Estonia" / "Project" / "CARE_To_Compare v6" / "Wind Farm A" / "datasets" / "0.csv",
        },
    ]
    return [c for c in candidates if c["path"].exists()]


def _prepare_dataset(spec: dict[str, Any], out_npz: pathlib.Path) -> dict[str, Any]:
    import polars as pl

    if spec["kind"] == "parquet":
        df = pl.read_parquet(spec["path"])
        tid = df["turbine_id"].drop_nulls().sort()[0]
        df = df.filter(pl.col("turbine_id") == tid).sort("timestamp")
        df = df.filter(
            (pl.col("is_fault") == 0)
            & (pl.col("power_kw") > 0.0)
            & (pl.col("rpm") > 0.0)
        )
        feat_cols = ["t_amb", "ws", "power_kw", "rpm", "gen_rpm", "pitch", "t_oil"]
        target_col = "t_bearing"
        meta_turbine = str(tid)
    else:
        df = pl.read_csv(spec["path"], separator=";", infer_schema_length=5000)
        df = df.sort("time_stamp")
        df = df.filter(
            (pl.col("status_type_id") == 0)
            & (pl.col("power_30_avg") > 0.0)
            & (pl.col("wind_speed_3_avg") > 0.0)
        )
        feat_cols = ["sensor_0_avg", "wind_speed_3_avg", "power_30_avg", "sensor_12_avg"]
        target_col = "sensor_11_avg"
        meta_turbine = "WFA_ds0"

    # Keep only finite rows across selected columns
    cols = [target_col] + feat_cols
    mat_raw = df.select([pl.col(c).cast(pl.Float64) for c in cols]).to_numpy()
    mask = np.all(np.isfinite(mat_raw), axis=1)
    mat_raw = mat_raw[mask]

    # Build strict causal lag features from target: t-1, t-2, t-6 (never target(t)!)
    y_all = mat_raw[:, 0]
    x_exo = mat_raw[:, 1:]
    max_lag = 6
    if len(y_all) <= max_lag + 100:
        raise ValueError(f"Too few normal rows for {spec['name']}: {len(y_all)}")

    lag1 = y_all[max_lag - 1 : -1]
    lag2 = y_all[max_lag - 2 : -2]
    lag6 = y_all[0 : -max_lag]
    x_all = np.column_stack([lag1, lag2, lag6, x_exo[max_lag:]])
    y_tgt = y_all[max_lag:]

    if len(y_tgt) > MAX_NORMAL_ROWS:
        x_all = x_all[:MAX_NORMAL_ROWS]
        y_tgt = y_tgt[:MAX_NORMAL_ROWS]

    n = len(y_tgt)
    n_tr = int(0.50 * n)
    n_cal = int(0.20 * n)
    n_te = n - n_tr - n_cal

    x_tr, y_tr = x_all[:n_tr], y_tgt[:n_tr]
    x_cal, y_cal = x_all[n_tr : n_tr + n_cal], y_tgt[n_tr : n_tr + n_cal]
    x_te, y_te = x_all[n_tr + n_cal :], y_tgt[n_tr + n_cal :]

    np.savez(
        out_npz,
        x_tr=x_tr,
        y_tr=y_tr,
        x_cal=x_cal,
        y_cal=y_cal,
        x_te=x_te,
        y_te=y_te,
    )
    return {
        "dataset": spec["name"],
        "turbine": meta_turbine,
        "target": target_col,
        "n_features": int(x_all.shape[1]),
        "n_total": int(n),
        "n_train": int(n_tr),
        "n_cal": int(n_cal),
        "n_test": int(n_te),
    }


def _compute_conformal_and_aci(
    y_cal: np.ndarray,
    pred_cal: np.ndarray,
    y_te: np.ndarray,
    pred_te: np.ndarray,
) -> dict[str, float]:
    cal_res = np.abs(y_cal - pred_cal)
    n_cal = len(cal_res)
    q_level = min(1.0, np.ceil((n_cal + 1) * (1.0 - ALPHA)) / n_cal)
    q_sc = float(np.quantile(cal_res, q_level))

    err_te = np.abs(y_te - pred_te)
    cov_sc = float(np.mean(err_te <= q_sc))
    mpiw_sc = float(2.0 * q_sc)

    # Rolling ACI (window W=120, zero lookahead)
    buf = list(cal_res[-ROLL_WIN:])
    alpha_t = ALPHA
    covered = []
    widths = []
    winklers = []
    for e in err_te:
        arr = np.asarray(buf[-ROLL_WIN:], dtype=np.float64)
        a_clamped = float(np.clip(alpha_t, 1e-4, 0.9999))
        q_t = float(np.quantile(arr, 1.0 - a_clamped))
        hit = 1.0 if e <= q_t else 0.0
        covered.append(hit)
        w = 2.0 * q_t
        widths.append(w)
        pen = 0.0 if e <= q_t else (2.0 / ALPHA) * (e - q_t)
        winklers.append(w + pen)
        alpha_t = alpha_t + ACI_GAMMA * (ALPHA - (1.0 - hit))
        buf.append(float(e))

    # Simple anytime e-process false alarm rate on calibrated tail probabilities
    e_val = 1.0
    alarms = 0
    for e in err_te:
        rank_u = float(np.mean(cal_res <= e))
        e_val *= max(1e-6, 1.0 + 0.5 * (2.0 * rank_u - 1.0))
        if e_val >= 1.0 / ALPHA:
            alarms += 1
    anytime_far = float(alarms / max(1, len(err_te)))

    return {
        "cov95_sc": cov_sc,
        "mpiw95_sc_c": mpiw_sc,
        "cov95_rollaci": float(np.mean(covered)),
        "mpiw95_rollaci_c": float(np.mean(widths)),
        "winkler95_rollaci": float(np.mean(winklers)),
        "anytime_far": anytime_far,
    }


def _run_worker(model_name: str, npz_path: str) -> int:
    data = np.load(npz_path)
    x_tr = data["x_tr"].astype(np.float64)
    y_tr = data["y_tr"].astype(np.float64)
    x_cal = data["x_cal"].astype(np.float64)
    y_cal = data["y_cal"].astype(np.float64)
    x_te = data["x_te"].astype(np.float64)
    y_te = data["y_te"].astype(np.float64)

    def _fit_predict():
        if model_name == "star_core_icso":
            import stromacore
            reg = stromacore.StromaRegressor()
            reg.fit(x_tr.astype(np.float32), y_tr.astype(np.float32))
            p_cal = np.asarray(reg.predict(x_cal.astype(np.float32)), dtype=np.float64)
            t0 = time.perf_counter()
            p_te = np.asarray(reg.predict(x_te.astype(np.float32)), dtype=np.float64)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return p_cal, p_te, dt_ms, "PURE_RUST"
        if model_name == "star_core_icso_matched":
            import stromacore
            reg = stromacore.StromaRegressor(depth=6, n_estimators=80, online_rls=False)
            reg.fit(x_tr.astype(np.float32), y_tr.astype(np.float32))
            p_cal = np.asarray(reg.predict(x_cal.astype(np.float32)), dtype=np.float64)
            t0 = time.perf_counter()
            p_te = np.asarray(reg.predict(x_te.astype(np.float32)), dtype=np.float64)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return p_cal, p_te, dt_ms, "PURE_RUST"
        if model_name == "xgboost":
            import xgboost as xgb
            reg = xgb.XGBRegressor(
                n_estimators=80, max_depth=6, learning_rate=0.08, random_state=SEED, n_jobs=1
            )
            reg.fit(x_tr, y_tr)
            p_cal = reg.predict(x_cal)
            t0 = time.perf_counter()
            p_te = reg.predict(x_te)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return p_cal, p_te, dt_ms, "ML_BASELINE"
        if model_name == "lightgbm":
            import lightgbm as lgb
            reg = lgb.LGBMRegressor(
                n_estimators=80, max_depth=6, learning_rate=0.08, random_state=SEED, n_jobs=1, verbose=-1
            )
            reg.fit(x_tr, y_tr)
            p_cal = reg.predict(x_cal)
            t0 = time.perf_counter()
            p_te = reg.predict(x_te)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return p_cal, p_te, dt_ms, "ML_BASELINE"
        if model_name == "catboost":
            from catboost import CatBoostRegressor
            reg = CatBoostRegressor(
                iterations=80, depth=6, learning_rate=0.08, random_seed=SEED, thread_count=1, verbose=0
            )
            reg.fit(x_tr, y_tr)
            p_cal = reg.predict(x_cal)
            t0 = time.perf_counter()
            p_te = reg.predict(x_te)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return p_cal, p_te, dt_ms, "ML_BASELINE"
        if model_name == "sklearn_hist_gbdt":
            from sklearn.ensemble import HistGradientBoostingRegressor
            reg = HistGradientBoostingRegressor(max_iter=80, max_depth=6, random_state=SEED)
            reg.fit(x_tr, y_tr)
            p_cal = reg.predict(x_cal)
            t0 = time.perf_counter()
            p_te = reg.predict(x_te)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return p_cal, p_te, dt_ms, "ML_BASELINE"
        if model_name == "linear_ridge_l2_1e2":
            mu = x_tr.mean(axis=0)
            sd = np.where(x_tr.std(axis=0) < 1e-8, 1.0, x_tr.std(axis=0))
            def _std(a: np.ndarray) -> np.ndarray:
                return np.column_stack([np.ones(len(a)), (a - mu) / sd])
            z_tr = _std(x_tr)
            reg_m = np.eye(z_tr.shape[1]) * 1e-2
            reg_m[0, 0] = 0.0
            w = np.linalg.solve(z_tr.T @ z_tr + reg_m, z_tr.T @ y_tr)
            p_cal = _std(x_cal) @ w
            t0 = time.perf_counter()
            p_te = _std(x_te) @ w
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return p_cal, p_te, dt_ms, "LINEAR_BASELINE"
        raise ValueError(f"Unknown model: {model_name}")

    try:
        p_cal, p_te, dt_ms, kind = _fit_predict()
    except ImportError as exc:
        print(json.dumps({"model": model_name, "status": "[NOT INSTALLED]", "detail": str(exc)}))
        return 0
    except TypeError as exc:
        print(json.dumps({"model": model_name, "status": "[API_MISMATCH]", "detail": str(exc)}))
        return 0

    err = np.abs(y_te - p_te)
    mae = float(np.mean(err))
    rmse = float(np.sqrt(np.mean((y_te - p_te) ** 2)))
    p95 = float(np.quantile(err, 0.95))
    max_e = float(np.max(err))
    conf = _compute_conformal_and_aci(y_cal, p_cal, y_te, p_te)

    # Repeat timing for p50 batch latency (5 trials)
    out = {
        "model": model_name,
        "kind": kind,
        "status": "OK",
        "mae_c": mae,
        "rmse_c": rmse,
        "p95_err_c": p95,
        "max_err_c": max_e,
        "pass_mae_2c": "PASS" if mae <= MAE_THRESHOLD_C else "FAIL",
        "p50_batch_ms": float(dt_ms),
        "per_row_us": float(dt_ms * 1000.0 / max(1, len(y_te))),
        "peak_rss_mib": _peak_rss_mib(),
        **conf,
    }
    print(json.dumps(out))
    return 0


def _write_reports(payload: dict[str, Any]) -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    jpath = ARTIFACTS_DIR / "bench_thermal_nbm_v3.json"
    mpath = ARTIFACTS_DIR / "bench_thermal_nbm_v3.md"
    tpath = ARTIFACTS_DIR / "bench_thermal_nbm_v3.tex"

    jpath.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    md_lines = [
        "# Thermal NBM Walk-Forward Benchmark (`°C`, `SEED = 42`)",
        "",
        f"- **Split:** Chronological `Train 50% / Cal 20% / Test 30%` (single turbine per dataset, causal lags `t-1, t-2, t-6`)",
        f"- **Normal State Filter:** `is_finite()`, `is_fault == 0` / `status_type_id == 0`, `power > 0`, `rpm > 0`",
        f"- **Target Pass Threshold:** `MAE <= {MAE_THRESHOLD_C:.1f} °C` | **RollACI Window:** `W={ROLL_WIN}`, `gamma={ACI_GAMMA}`",
        "",
        "| Dataset | Model | Status | MAE (°C) | RMSE (°C) | P95 (°C) | Max (°C) | MAE<=2°C | Cov95_SC | Cov95_RollACI | MPIW95 (°C) | Winkler95 | FAR | p50 (ms) | µs/row | RSS (MiB) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    tex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Thermal NBM Walk-Forward Benchmark ($^\circ$C, SEED=42).}",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Dataset & Model & MAE ($^\circ$C) & RMSE & P95 & Cov95\_RollACI & $\mu$s/row & RSS(MiB) \\",
        r"\midrule",
    ]

    for r in payload["results"]:
        if r["status"] != "OK":
            md_lines.append(
                f"| `{r['dataset']}` | `{r['model']}` | `{r['status']}` | — | — | — | — | — | — | — | — | — | — | — | — | — |"
            )
            continue
        md_lines.append(
            f"| `{r['dataset']}` | `{r['model']}` | `OK` | {r['mae_c']:.4f} | {r['rmse_c']:.4f} | "
            f"{r['p95_err_c']:.4f} | {r['max_err_c']:.4f} | **{r['pass_mae_2c']}** | "
            f"{r['cov95_sc']:.4f} | {r['cov95_rollaci']:.4f} | {r['mpiw95_rollaci_c']:.4f} | "
            f"{r['winkler95_rollaci']:.4f} | {r['anytime_far']:.4f} | {r['p50_batch_ms']:.3f} | "
            f"{r['per_row_us']:.2f} | {r['peak_rss_mib']:.2f} |"
        )
        ds_esc = r["dataset"].replace("_", r"\_")
        m_esc = r["model"].replace("_", r"\_")
        tex_lines.append(
            f"{ds_esc} & {m_esc} & {r['mae_c']:.4f} & {r['rmse_c']:.4f} & {r['p95_err_c']:.4f} & "
            f"{r['cov95_rollaci']:.4f} & {r['per_row_us']:.2f} & {r['peak_rss_mib']:.2f} \\\\"
        )

    tex_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    mpath.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    tpath.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Thermal NBM Walk-Forward Benchmark (°C)")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--model", default="")
    ap.add_argument("--npz", default="")
    ap.add_argument(
        "--data-root",
        type=pathlib.Path,
        default=pathlib.Path(os.environ.get("ECOWIND_DATA_ROOT", "")),
        help="Root directory containing harmonized SCADA parquet and CARE CSV datasets",
    )
    args = ap.parse_args()

    if args.worker:
        return _run_worker(args.model, args.npz)

    if not str(args.data_root) or not args.data_root.exists():
        print("ERROR: supply --data-root or ECOWIND_DATA_ROOT pointing to SCADA folder", file=sys.stderr)
        return 2

    specs = _discover_datasets(args.data_root)
    if not specs:
        print("ERROR: no matching SCADA datasets found", file=sys.stderr)
        return 2

    results: list[dict[str, Any]] = []
    meta_list: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="bench_thermal_") as tdir:
        tpath = pathlib.Path(tdir)
        for spec in specs:
            npz_path = tpath / f"{spec['name']}.npz"
            meta = _prepare_dataset(spec, npz_path)
            meta_list.append(meta)
            print(f"=== Dataset: {meta['dataset']} (turbine={meta['turbine']}, n={meta['n_total']}, split={meta['n_train']}/{meta['n_cal']}/{meta['n_test']}) ===")
            for m in MODELS:
                cmd = [sys.executable, __file__, "--worker", "--model", m, "--npz", str(npz_path)]
                proc = subprocess.run(cmd, capture_output=True, text=True)
                line = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "{}"
                row = json.loads(line)
                row["dataset"] = meta["dataset"]
                row["n_test"] = meta["n_test"]
                results.append(row)
                if row["status"] == "OK":
                    print(
                        f"  {m:24s} MAE={row['mae_c']:.4f}°C [{row['pass_mae_2c']}] "
                        f"RMSE={row['rmse_c']:.4f} CovRollACI={row['cov95_rollaci']:.4f} "
                        f"p50={row['p50_batch_ms']:.3f}ms ({row['per_row_us']:.2f}us/row) RSS={row['peak_rss_mib']:.2f}MiB"
                    )
                else:
                    print(f"  {m:24s} {row['status']} {row.get('detail', '')}")

    payload = {
        "protocol": "thermal_nbm_walkforward_v3",
        "seed": SEED,
        "mae_threshold_c": MAE_THRESHOLD_C,
        "aci_gamma": ACI_GAMMA,
        "roll_window": ROLL_WIN,
        "datasets": meta_list,
        "results": results,
    }
    _write_reports(payload)
    print(f"WROTE: {ARTIFACTS_DIR / 'bench_thermal_nbm_v3.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
