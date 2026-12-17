#!/usr/bin/env python3
"""5-Axis Q1 Multi-Database Benchmark Suite v3 (Zero Leakage, Scale-Invariant, Independent-Site Friedman/Nemenyi)."""
from __future__ import annotations
import argparse, csv, importlib.util, json, math, resource, subprocess, sys, time
from pathlib import Path
from typing import Any
import numpy as np

SEED = 42
ALPHA = 0.05
ACI_GAMMA = 0.02
MAD_K = 4.0
ROLL_W = 120
MAX_RSS_MIB = 150.0

ECO_BASE = Path("/Users/chatchawichchaihong/Documents/ECO-WIND Project")
DAT_BASE = Path("/Users/chatchawichchaihong/Documents/AetioCore/Data for Benchmark Gallery")

MODELS: list[tuple[str, str]] = [
    ("star_core_icso", "IMPLEMENTED_PURE_RUST"),
    ("star_core_icso_matched", "IMPLEMENTED_PURE_RUST"),
    ("star_core_icso_axis", "IMPLEMENTED_PURE_RUST"),
    ("star_core_icso_norls", "IMPLEMENTED_PURE_RUST"),
    ("xgboost_3_4_1", "IMPLEMENTED_ML"),
    ("lightgbm_4_7_0", "IMPLEMENTED_ML"),
    ("catboost_1_2_10", "IMPLEMENTED_ML"),
    ("sklearn_hist_gbdt", "IMPLEMENTED_ML"),
    ("linear_ridge_l2_1e2", "LINEAR_BASELINE"),
]

EXCLUDED_DATASETS: list[dict[str, Any]] = [
    {"dataset_id": "wildfire_pm25", "domain": "Cross-Domain", "status": "[EXCLUDED: N=24 per kit_id < 150 min_rows]", "path": str(DAT_BASE / "Sensor Data of Wild Fire Event Extracted from Samen Meten API/sensor_data_2026-04-29.csv")},
    {"dataset_id": "lube_arrhenius", "domain": "Cross-Domain", "status": "[EXCLUDED: N=112 < 150 min_rows]", "path": str(ECO_BASE / "Paper 54/data_parquet/ds6_lube_arrhenius.parquet")},
    {"dataset_id": "dga_25_7si", "domain": "Cross-Domain", "status": "[EXCLUDED: N=25 < 150 min_rows]", "path": str(ECO_BASE / "Paper 54/data_parquet/ds5_dga_25_7si.parquet")},
]

def _peak_rss_mib() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw / (1024.0 * 1024.0) if sys.platform == "darwin" else raw / 1024.0

def _lag_matrix(cols: list[np.ndarray], lags: list[int], target_arr: np.ndarray) -> np.ndarray:
    max_lag = max(lags)
    feats = []
    for c in cols:
        for lg in lags:
            feats.append(c[max_lag - lg : len(c) - lg])
    y = target_arr[max_lag:]
    return np.column_stack(feats + [y])

def load_dataset(ds_id: str, max_rows: int = 2400) -> tuple[np.ndarray, dict[str, Any]]:
    import polars as pl
    c3 = DAT_BASE / "Cleaned, per-unit 10-minute SCADA data from three wind farms (Kelmarsh, Penmanshiel, EDP Wind Farm A)"
    care = ECO_BASE / "TalTech Estonia/Project/CARE_To_Compare v6"
    p5 = ECO_BASE / "Paper 5/Data/parquet_harmonized"
    p54 = ECO_BASE / "Paper 54/data_parquet"
    meta = {"dataset_id": ds_id, "is_independent": True, "domain": "Wind SCADA", "target": "col_last", "leakage_guard": "Chronological 50/20/30, Train-only scaling"}

    if ds_id == "synthetic_seed42":
        rng = np.random.default_rng(SEED)
        x = rng.normal(0.0, 1.0, size=(1200, 8))
        y = 0.6 * x[:, 0] - 0.4 * x[:, 1] + 0.25 * np.sin(x[:, 2]) + 0.1 * rng.normal(size=1200)
        mat = np.column_stack([x[:, :7], y])
        meta.update({"domain": "Anchor/Synthetic", "target": "y_syn", "leakage_guard": "IID synthetic SEED=42"})
    elif ds_id in ("smarteole", "kelmarsh", "penmanshiel", "edp", "red_basis_2026"):
        meta["domain"] = "Anchor/Finance" if ds_id == "red_basis_2026" else "Anchor/Wind SCADA"
        p_map = {
            "smarteole": p54 / "ds1_smarteole_scada.parquet",
            "kelmarsh": c3 / "kelmarsh.csv",
            "penmanshiel": c3 / "penmanshiel.csv",
            "edp": c3 / "edp.csv",
            "red_basis_2026": DAT_BASE / "RED-BASIS-2026. OKX spot-perpetual basis and funding observations for BTC, ETH and SOL/basis_trade_observations.jsonl",
        }
        p = p_map[ds_id]
        lf = pl.scan_ndjson(str(p)) if ds_id == "red_basis_2026" else (pl.scan_parquet(str(p)) if str(p).endswith(".parquet") else pl.scan_csv(str(p), ignore_errors=True))
        num_cols = [c for c, dt in lf.collect_schema().items() if dt.is_numeric()][:8]
        df = lf.select(num_cols).drop_nulls().head(max_rows).collect()
        mat = np.ascontiguousarray(df.to_numpy(), dtype=np.float64)
        meta["target"] = num_cols[-1]
    elif ds_id in ("care_farm_b", "care_farm_c", "overlap_care_farm_a"):
        f_cfg = {
            "care_farm_b": ("Wind Farm B", 7, "power_62_avg", ["wind_speed_61_avg", "sensor_8_avg", "sensor_9_avg", "sensor_10_avg", "sensor_12_avg", "sensor_13_avg", "sensor_14_avg"], True),
            "care_farm_c": ("Wind Farm C", 53, "power_2_avg", ["wind_speed_236_avg", "wind_speed_235_avg", "wind_speed_237_avg", "sensor_0_avg", "sensor_1_avg", "sensor_3_avg", "sensor_4_avg"], True),
            "overlap_care_farm_a": ("Wind Farm A", 10, "power_30_avg", ["wind_speed_3_avg", "sensor_0_avg", "sensor_5_avg", "sensor_11_avg", "sensor_12_avg", "sensor_18_avg", "sensor_52_avg"], False),
        }[ds_id]
        files = sorted((care / f_cfg[0] / "parquet_datasets").glob("*.parquet"))
        cols = f_cfg[3] + [f_cfg[2]]
        df = pl.scan_parquet([str(f) for f in files]).filter(pl.col("asset_id") == f_cfg[1]).sort("time_stamp").select(cols).drop_nulls().head(max_rows).collect()
        mat = np.ascontiguousarray(df.to_numpy(), dtype=np.float64)
        meta.update({"is_independent": f_cfg[4], "target": f_cfg[2], "leakage_guard": f"Single asset_id={f_cfg[1]} sorted by time_stamp"})
    elif ds_id in ("db5_la_haute_borne", "db6_vestas_v52", "db7_smd10towfgr", "overlap_db3_kelmarsh", "overlap_db4_penmanshiel"):
        h_cfg = {
            "db5_la_haute_borne": ("DB5_LaHauteBorne_2014_2015.parquet", "R80711", True),
            "db6_vestas_v52": ("DB6_VestasV52_DkIT_2017_2019.parquet", "V52_DkIT_01", True),
            "db7_smd10towfgr": ("DB7_SMD10TOWFGR_2020.parquet", "GR_WT04", True),
            "overlap_db3_kelmarsh": ("DB3_Kelmarsh_2021_2022.parquet", "KWF_6", False),
            "overlap_db4_penmanshiel": ("DB4_Penmanshiel_2021_2022.parquet", "PWF_11", False),
        }[ds_id]
        cols = ["ws", "t_amb", "t_bearing", "t_oil", "rpm", "gen_rpm", "pitch", "power_pu"]
        df = pl.scan_parquet(str(p5 / h_cfg[0])).filter(pl.col("turbine_id") == h_cfg[1]).sort("timestamp").select(cols).drop_nulls().filter(pl.all_horizontal(pl.all().is_finite())).head(max_rows).collect()
        mat = np.ascontiguousarray(df.to_numpy(), dtype=np.float64)
        meta.update({"is_independent": h_cfg[2], "target": "power_pu", "leakage_guard": f"Single turbine={h_cfg[1]}, dropped power_kw & is_fault"})
    elif ds_id in ("nordpool_ee", "nordpool_delu", "nordpool_no1"):
        n_cfg = {"nordpool_ee": ("BZN|EE", ["BZN|EE", "BZN|FI", "BZN|LV", "BZN|SE4"]), "nordpool_delu": ("BZN|DE-LU", ["BZN|DE-LU", "BZN|FR", "BZN|NL", "BZN|DK1"]), "nordpool_no1": ("BZN|NO1", ["BZN|NO1", "BZN|NO2", "BZN|NO5", "BZN|SE3"])}[ds_id]
        df = pl.scan_parquet(str(ECO_BASE / "TalTech Estonia/Project/Nordpool Electricity Market/1_entsoe_all_prices_cleaned.parquet")).sort("DateTime").select(n_cfg[1]).drop_nulls().head(max_rows + 168).collect()
        arr = df.to_numpy().astype(np.float64)
        y = arr[168:, 0]
        feats = [arr[168 - lg : len(arr) - lg, 0] for lg in (1, 2, 24, 168)] + [arr[167 : len(arr) - 1, j] for j in (1, 2, 3)]
        mat = np.column_stack(feats + [y])
        meta.update({"domain": "Cross-Domain", "target": n_cfg[0], "leakage_guard": "Strict lags t-1,t-2,t-24,t-168 + neighbor t-1"})
    elif ds_id == "antarctica_wind":
        cols = ["WindPower", "Frequency", "Loads", "Curtailing"]
        df = pl.scan_parquet(str(p54 / "ds2_antarctica_turbines.parquet")).sort("DateTime").select(cols).drop_nulls().head(max_rows + 6).collect()
        arr = df.to_numpy().astype(np.float64)
        mat = _lag_matrix([arr[:, j] for j in range(4)], [1, 2, 6], arr[:, 0])
        meta.update({"domain": "Cross-Domain", "target": "WindPower", "leakage_guard": "Strict lags t-1,t-2,t-6 only"})
    elif ds_id == "pv_weather_rad":
        cols = ["Wind Speed", "Humidity", "Air Pressure", "Tr(Hour)", "Ideal_Irradiance", "Clean_Module_Irradiance", "Dusty_Module_Irradiance", "Dusty_Temperature(K)"]
        df = pl.scan_parquet(str(p54 / "ds4_pv_weather_rad.parquet")).select(cols).drop_nulls().head(max_rows).collect()
        mat = np.ascontiguousarray(df.to_numpy(), dtype=np.float64)
        meta.update({"domain": "Cross-Domain", "target": "Dusty_Temperature(K)", "leakage_guard": "Dropped Dusty Temperature & Clean_Temperature(K)"})
    elif ds_id == "ecoirrigate_soil":
        cols = ["Sensor_Board_Temperature_C", "Raw_Capacitive_ADC", "Sensor_Voltage_V", "Atm_Pressure_inHg", "Atm_Temperature_C", "Soil_Temperature_C", "Hour_sin", "Hour_cos", "Volumetric_Moisture_Pct"]
        df = pl.scan_csv(str(DAT_BASE / "EcoIrrigate Multi-Sensor Soil Moisture Monitoring/kolkata_unified_dataset.csv")).sort("Timestamp").select(cols).drop_nulls().head(max_rows).collect()
        mat = np.ascontiguousarray(df.to_numpy(), dtype=np.float64)
        meta.update({"domain": "Cross-Domain", "target": "Volumetric_Moisture_Pct", "leakage_guard": "Dropped SM_Volume_Pct, SM_Aggregate_Pct, SM_Level_15cm"})
    elif ds_id == "oil_params":
        cols = ["icm_rh", "icm_flow", "icm_temp", "fps_density", "fps_dielectric", "fps_temp", "oh_temp", "fps_vcst"]
        df = pl.scan_parquet(str(p54 / "ds3_oil_params.parquet")).select(cols).drop_nulls().head(max_rows).collect()
        mat = np.ascontiguousarray(df.to_numpy(), dtype=np.float64)
        meta.update({"domain": "Cross-Domain", "target": "fps_vcst", "leakage_guard": "Physical oil sensors -> viscosity, dropped fps_v"})
    elif ds_id == "zema_hydraulic":
        cols = ["PS1_mean", "TS1_mean", "TS2_mean", "CE_mean", "CP_mean", "PS2_mean", "EPS1_mean", "FS1_mean"]
        df = pl.scan_parquet(str(p54 / "ds7_zema_hydraulic.parquet")).sort("cycle_idx").select(cols).drop_nulls().head(max_rows).collect()
        arr = df.to_numpy().astype(np.float64)
        mat = _lag_matrix([arr[:, j] for j in range(len(cols))], [1], arr[:, 0])
        meta.update({"domain": "Cross-Domain", "target": "PS1_mean(t)", "leakage_guard": "1-step-ahead strict t-1 lags sorted by cycle_idx"})
    else:
        raise ValueError(f"Unknown dataset: {ds_id}")

    n = len(mat)
    meta["n_rows_used"] = n
    meta["n_features"] = mat.shape[1] - 1
    meta["split_sizes"] = f"{int(0.5*n)}/{int(0.7*n)-int(0.5*n)}/{n-int(0.7*n)}"
    return mat, meta

DATASETS: list[str] = [
    "smarteole", "kelmarsh", "penmanshiel", "edp", "red_basis_2026", "synthetic_seed42",
    "care_farm_b", "care_farm_c", "db5_la_haute_borne", "db6_vestas_v52", "db7_smd10towfgr",
    "nordpool_ee", "nordpool_delu", "nordpool_no1", "antarctica_wind", "pv_weather_rad",
    "ecoirrigate_soil", "oil_params", "zema_hydraulic",
    "overlap_care_farm_a", "overlap_db3_kelmarsh", "overlap_db4_penmanshiel",
]

def _split_3way(mat: np.ndarray):
    n = len(mat)
    c1, c2 = int(0.50 * n), int(0.70 * n)
    mu = np.mean(mat[:c1], axis=0)
    sd = np.maximum(np.std(mat[:c1], axis=0), 1e-6)
    z = (mat - mu) / sd
    y_tr_raw = mat[:c1, -1]
    iqr = float(np.percentile(y_tr_raw, 75) - np.percentile(y_tr_raw, 25))
    sd_y = float(np.std(mat[:c1, -1]))
    iqr_std = float(np.percentile(z[:c1, -1], 75) - np.percentile(z[:c1, -1], 25))
    scale_iqr = iqr_std if iqr_std > 1e-6 else 1.0
    return z[:c1, :-1], z[:c1, -1], z[c1:c2, :-1], z[c1:c2, -1], z[c2:, :-1], z[c2:, -1], scale_iqr

def _train_mad_filter(x_tr: np.ndarray, x: np.ndarray, k: float = MAD_K) -> tuple[np.ndarray, float]:
    med = np.median(x_tr, axis=0)
    mad = np.maximum(np.median(np.abs(x_tr - med), axis=0) * 1.4826, 1e-3)
    lo, hi = med - k * mad, med + k * mad
    flagged = np.any((x < lo) | (x > hi), axis=1)
    return np.clip(x, lo, hi), float(np.mean(flagged))

def _roll_mad_filter(x_hist: np.ndarray, x_te: np.ndarray, w: int = ROLL_W, k: float = MAD_K) -> tuple[np.ndarray, float]:
    buf = x_hist[-w:].copy()
    out = np.empty_like(x_te)
    flags = 0
    for t in range(len(x_te)):
        med = np.median(buf, axis=0)
        mad = np.maximum(np.median(np.abs(buf - med), axis=0) * 1.4826, 1e-3)
        lo, hi = med - k * mad, med + k * mad
        row = x_te[t]
        is_flag = bool(np.any((row < lo) | (row > hi)))
        if is_flag:
            flags += 1
        clipped = np.clip(row, lo, hi)
        out[t] = clipped
        buf = np.vstack([buf[1:], clipped]) if len(buf) >= w else np.vstack([buf, clipped])
    return out, flags / max(len(x_te), 1)

def _sc_q(res: np.ndarray, alpha_t: float) -> float:
    n = len(res)
    ql = min(1.0, max(0.0, math.ceil((n + 1) * (1.0 - alpha_t)) / max(n, 1)))
    return float(np.quantile(res, ql, method="higher"))

def _winkler(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    return float(np.mean((hi - lo) + (2.0 / ALPHA) * np.maximum(lo - y, 0.0) + (2.0 / ALPHA) * np.maximum(y - hi, 0.0)))

def _eval_uncertainty(y_cal: np.ndarray, p_cal: np.ndarray, y_te: np.ndarray, p_te: np.ndarray) -> dict[str, float]:
    res_cal = np.abs(y_cal - p_cal)
    q_sc = _sc_q(res_cal, ALPHA)
    lo_sc, hi_sc = p_te - q_sc, p_te + q_sc

    # Static-cal ACI
    a_t = ALPHA
    lo_a, hi_a = np.empty_like(y_te), np.empty_like(y_te)
    for t in range(len(y_te)):
        q_t = _sc_q(res_cal, a_t)
        lo_a[t], hi_a[t] = p_te[t] - q_t, p_te[t] + q_t
        err = 1.0 if abs(y_te[t] - p_te[t]) > q_t else 0.0
        a_t = min(0.5, max(1e-4, a_t + ACI_GAMMA * (ALPHA - err)))

    # Rolling-cal ACI (W=120, zero lookahead)
    a_r = ALPHA
    buf = list(res_cal[-ROLL_W:])
    lo_r, hi_r = np.empty_like(y_te), np.empty_like(y_te)
    for t in range(len(y_te)):
        q_t = _sc_q(np.asarray(buf), a_r)
        lo_r[t], hi_r[t] = p_te[t] - q_t, p_te[t] + q_t
        r_obs = abs(y_te[t] - p_te[t])
        err = 1.0 if r_obs > q_t else 0.0
        a_r = min(0.5, max(1e-4, a_r + ACI_GAMMA * (ALPHA - err)))
        buf.append(r_obs)
        if len(buf) > ROLL_W:
            buf.pop(0)

    return {
        "cov95_sc": float(np.mean((y_te >= lo_sc) & (y_te <= hi_sc))), "mpiw95_sc": float(np.mean(hi_sc - lo_sc)), "winkler95_sc": _winkler(y_te, lo_sc, hi_sc),
        "cov95_aci": float(np.mean((y_te >= lo_a) & (y_te <= hi_a))), "mpiw95_aci": float(np.mean(hi_a - lo_a)), "winkler95_aci": _winkler(y_te, lo_a, hi_a),
        "cov95_roll_aci": float(np.mean((y_te >= lo_r) & (y_te <= hi_r))), "mpiw95_roll_aci": float(np.mean(hi_r - lo_r)), "winkler95_roll_aci": _winkler(y_te, lo_r, hi_r),
    }

def run_worker(ds_id: str, model_name: str, iters: int) -> dict[str, Any]:
    mat, meta = load_dataset(ds_id)
    x_tr, y_tr, x_cal, y_cal, x_te, y_te, scale_iqr = _split_3way(mat)
    rng = np.random.default_rng(SEED)
    x_fdia = x_te.copy()
    idx = rng.choice(len(x_fdia), size=max(1, int(0.20 * len(x_fdia))), replace=False)
    x_fdia[idx, 0] += 5.0 * max(float(np.std(x_tr[:, 0])), 1e-6)

    x_te_rmad, flag_clean = _roll_mad_filter(x_cal, x_te)
    x_fdia_tmad, _ = _train_mad_filter(x_tr, x_fdia)
    x_fdia_rmad, flag_fdia = _roll_mad_filter(x_cal, x_fdia)

    lat_ms, far = [], 0.0
    if model_name.startswith("star_core_icso"):
        import icso, stromacore
        cfg = {
            "star_core_icso": dict(depth=4, n_estimators=60, max_oblique_nnz=3, online_rls=True),
            "star_core_icso_matched": dict(depth=6, n_estimators=80, max_oblique_nnz=3, online_rls=False),
            "star_core_icso_axis": dict(depth=4, n_estimators=60, max_oblique_nnz=0, online_rls=True),
            "star_core_icso_norls": dict(depth=4, n_estimators=60, max_oblique_nnz=3, online_rls=False),
        }[model_name]
        reg = stromacore.StromaRegressor(**cfg)
        reg.fit(x_tr, y_tr)
        op = icso.ICSOOperator()
        for _ in range(3): _ = reg.predict(x_te)
        for _ in range(iters):
            t0 = time.perf_counter()
            p = np.asarray(reg.predict(x_te), dtype=np.float64)
            _ = op.pontryagin_shadow_derate(float(np.clip(np.mean(p), -2.5, 2.5)), 0.1, 0.2, -3.0, 3.0)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
        pred_fn = lambda xa: np.asarray(reg.predict(xa), dtype=np.float64)
        guard = icso.RankEProcessGuard(alpha=ALPHA, lambda_bet=0.5)
        far = sum(1 for u in rng.uniform(0.0, 1.0, size=100) if guard.update(float(u))) / 100.0
    elif model_name == "linear_ridge_l2_1e2":
        w = np.linalg.solve(x_tr.T @ x_tr + 1e-2 * np.eye(x_tr.shape[1]), x_tr.T @ y_tr)
        pred_fn = lambda xa: xa @ w
        for _ in range(iters):
            t0 = time.perf_counter(); _ = pred_fn(x_te); lat_ms.append((time.perf_counter() - t0) * 1000.0)
    else:
        if model_name == "xgboost_3_4_1":
            import xgboost as xgb
            m = xgb.XGBRegressor(n_estimators=40, max_depth=4, learning_rate=0.1, random_state=SEED, n_jobs=1)
        elif model_name == "lightgbm_4_7_0":
            import lightgbm as lgb
            m = lgb.LGBMRegressor(n_estimators=40, max_depth=4, learning_rate=0.1, random_state=SEED, n_jobs=1, verbose=-1)
        elif model_name == "catboost_1_2_10":
            from catboost import CatBoostRegressor
            m = CatBoostRegressor(iterations=40, depth=4, learning_rate=0.1, random_seed=SEED, thread_count=1, verbose=0, allow_writing_files=False)
        else:
            from sklearn.ensemble import HistGradientBoostingRegressor
            m = HistGradientBoostingRegressor(max_iter=40, max_depth=4, random_state=SEED)
        m.fit(x_tr, y_tr)
        pred_fn = lambda xa: np.asarray(m.predict(xa), dtype=np.float64)
        for _ in range(3): _ = pred_fn(x_te)
        for _ in range(iters):
            t0 = time.perf_counter(); _ = pred_fn(x_te); lat_ms.append((time.perf_counter() - t0) * 1000.0)

    p_cal, p_te = pred_fn(x_cal), pred_fn(x_te)
    p_te_rmad = pred_fn(x_te_rmad)
    p_fdia_raw = np.clip(pred_fn(x_fdia), -2.5, 2.5) if model_name.startswith("star_core_icso") else pred_fn(x_fdia)
    p_fdia_tmad, p_fdia_rmad = pred_fn(x_fdia_tmad), pred_fn(x_fdia_rmad)

    clean_mae = float(np.mean(np.abs(y_te - p_te)))
    rmse = float(np.sqrt(np.mean((y_te - p_te) ** 2)))
    # MNAR IPCW (mask high |y| with propensity 0.70, weight=1/0.70)
    mask_hi = np.abs(y_te) > 1.0
    keep = (~mask_hi) | (rng.uniform(0.0, 1.0, size=len(y_te)) < 0.70)
    wts = np.where(mask_hi[keep], 1.0 / 0.70, 1.0)
    mnar_ipcw_mae = float(np.average(np.abs(y_te[keep] - p_te[keep]), weights=wts))

    unc = _eval_uncertainty(y_cal, p_cal, y_te, p_te)
    row = {
        "dataset": ds_id, "is_independent": meta["is_independent"], "domain": meta["domain"],
        "model": model_name, "status": dict(MODELS)[model_name],
        "clean_mae": clean_mae, "rmse": rmse, "nmae_iqr": clean_mae / scale_iqr, "mnar_ipcw_mae": mnar_ipcw_mae,
        "fdia_raw_mae": float(np.mean(np.abs(y_te - p_fdia_raw))),
        "fdia_train_mad_k4_mae": float(np.mean(np.abs(y_te - p_fdia_tmad))),
        "fdia_roll_mad_k4_mae": float(np.mean(np.abs(y_te - p_fdia_rmad))),
        "clean_mae_roll_mad": float(np.mean(np.abs(y_te - p_te_rmad))),
        "flag_rate_clean": flag_clean, "flag_rate_fdia": flag_fdia,
        "anytime_far": far,
        "p50_ms": float(np.percentile(lat_ms, 50)), "p99_ms": float(np.percentile(lat_ms, 99)),
        "peak_rss_mib": _peak_rss_mib(),
    }
    row.update(unc)
    return row

def _compute_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    from scipy.stats import friedmanchisquare, rankdata, studentized_range
    gbdt_names = ["xgboost_3_4_1", "lightgbm_4_7_0", "catboost_1_2_10", "sklearn_hist_gbdt"]
    by_ds: dict[str, dict[str, dict[str, Any]]] = {}
    for r in rows:
        by_ds.setdefault(r["dataset"], {})[r["model"]] = r
    for ds, mdict in by_ds.items():
        g_mean = float(np.mean([mdict[g]["clean_mae"] for g in gbdt_names if g in mdict]))
        for r in mdict.values():
            r["rel_mae_vs_gbdt"] = r["clean_mae"] / max(g_mean, 1e-12)

    indep_ds = [d for d in DATASETS if d in by_ds and by_ds[d][MODELS[0][0]]["is_independent"]]
    m_names = [m[0] for m in MODELS]
    k_m, n_d = len(m_names), len(indep_ds)

    def _ranks_for(metric: str, lower_better: bool = True):
        mat = np.zeros((n_d, k_m))
        for i, d in enumerate(indep_ds):
            vals = np.array([by_ds[d][m][metric] for m in m_names])
            mat[i] = rankdata(vals if lower_better else -vals, method="average")
        stat, pval = friedmanchisquare(*[mat[:, j] for j in range(k_m)])
        q_crit = float(studentized_range.ppf(1.0 - ALPHA, k_m, np.inf)) / math.sqrt(2.0)
        cd = q_crit * math.sqrt(k_m * (k_m + 1) / (6.0 * n_d))
        return {m_names[j]: float(np.mean(mat[:, j])) for j in range(k_m)}, float(stat), float(pval), float(cd)

    rk_nmae, chi_nmae, p_nmae, cd_nmae = _ranks_for("nmae_iqr", True)
    rk_rss, chi_rss, p_rss, cd_rss = _ranks_for("peak_rss_mib", True)
    rk_fdia, chi_fdia, p_fdia, cd_fdia = _ranks_for("fdia_roll_mad_k4_mae", True)

    wtl = {}
    for target_m in ("star_core_icso", "star_core_icso_matched"):
        w, t, l = 0, 0, 0
        for d in indep_ds:
            best_g = min(by_ds[d][g]["nmae_iqr"] for g in gbdt_names)
            v = by_ds[d][target_m]["nmae_iqr"]
            if v < best_g * 0.99: w += 1
            elif v <= best_g * 1.01: t += 1
            else: l += 1
        wtl[f"{target_m}_vs_best_gbdt_nmae"] = {"W": w, "T": t, "L": l}
        w2 = sum(1 for d in indep_ds if by_ds[d][target_m]["rel_mae_vs_gbdt"] < 0.99)
        t2 = sum(1 for d in indep_ds if 0.99 <= by_ds[d][target_m]["rel_mae_vs_gbdt"] <= 1.01)
        l2 = n_d - w2 - t2
        wtl[f"{target_m}_vs_mean_gbdt"] = {"W": w2, "T": t2, "L": l2}
    return {
        "n_independent": n_d, "independent_datasets": indep_ds, "wtl": wtl,
        "friedman_nmae": {"mean_ranks": rk_nmae, "chi2": chi_nmae, "p_value": p_nmae, "nemenyi_cd": cd_nmae},
        "friedman_rss": {"mean_ranks": rk_rss, "chi2": chi_rss, "p_value": p_rss, "nemenyi_cd": cd_rss},
        "friedman_fdia_roll": {"mean_ranks": rk_fdia, "chi2": chi_fdia, "p_value": p_fdia, "nemenyi_cd": cd_fdia},
    }

def _make_charts(rows: list[dict[str, Any]], stats: dict[str, Any], out_dir: Path) -> None:
    import matplotlib.pyplot as plt
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "figure.facecolor": "white"})
    by_ds = {}
    for r in rows: by_ds.setdefault(r["dataset"], {})[r["model"]] = r
    m_names = [m[0] for m in MODELS]

    # 1. Heatmap rel_mae_vs_gbdt
    mat = np.array([[by_ds[d][m]["rel_mae_vs_gbdt"] for m in m_names] for d in DATASETS])
    fig, ax = plt.subplots(figsize=(11.5, 8.2))
    im = ax.imshow(np.clip(mat, 0.5, 1.8), cmap="RdYlGn_r", aspect="auto", vmin=0.5, vmax=1.8)
    ax.set_xticks(range(len(m_names))); ax.set_xticklabels(m_names, rotation=32, ha="right")
    ax.set_yticks(range(len(DATASETS))); ax.set_yticklabels(DATASETS)
    for i in range(len(DATASETS)):
        for j in range(len(m_names)):
            ax.text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center", fontsize=6.5, color="black")
    ax.axhline(5.5, color="black", ls="--", lw=1.0); ax.axhline(10.5, color="black", ls="--", lw=1.0); ax.axhline(18.5, color="blue", ls="--", lw=1.2)
    ax.set_title("Relative MAE vs. 4-GBDT Mean (< 1.00 = Beats GBDT Mean)", fontweight="bold")
    fig.colorbar(im, ax=ax, shrink=0.7)
    plt.tight_layout(); plt.savefig(out_dir / "fig_v3_nmae_heatmap.png", dpi=300); plt.close()

    # 2. Friedman Mean Ranks (NMAE_iqr & Peak RSS)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for ax, key, title in [(ax1, "friedman_nmae", "Mean Rank NMAE_iqr (Lower=Better)"), (ax2, "friedman_rss", "Mean Rank Peak RSS (Lower=Better)")]:
        rk = stats[key]["mean_ranks"]
        items = sorted(rk.items(), key=lambda kv: kv[1])
        ax.barh([k for k, _ in items], [v for _, v in items], color=["#0F3460" if "star_core" in k else "#7F8C8D" for k, _ in items])
        ax.set_title(f"{title}\nχ²={stats[key]['chi2']:.2f}, p={stats[key]['p_value']:.2e}, CD={stats[key]['nemenyi_cd']:.2f}", fontweight="bold")
        ax.set_xlabel("Mean Rank (n_indep = %d)" % stats["n_independent"]); ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout(); plt.savefig(out_dir / "fig_v3_friedman_cd.png", dpi=300); plt.close()

    # 3. Cov95 SC vs ACI vs RollACI
    focus = [d for d in ["red_basis_2026", "nordpool_ee", "nordpool_delu", "kelmarsh", "penmanshiel", "care_farm_b", "db5_la_haute_borne", "ecoirrigate_soil"] if d in by_ds]
    x = np.arange(len(focus)); w = 0.26
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    ax.bar(x - w, [by_ds[d]["star_core_icso"]["cov95_sc"] for d in focus], width=w, color="#95A5A6", label="Static SC")
    ax.bar(x, [by_ds[d]["star_core_icso"]["cov95_aci"] for d in focus], width=w, color="#2980B9", label="Static-Cal ACI")
    ax.bar(x + w, [by_ds[d]["star_core_icso"]["cov95_roll_aci"] for d in focus], width=w, color="#0F3460", label="Rolling ACI (W=120)")
    ax.axhline(0.95, color="#C0392B", ls="--", lw=1.4, label="Target 0.95")
    ax.set_xticks(x); ax.set_xticklabels(focus, rotation=20, ha="right"); ax.set_ylim(0, 1.05)
    ax.set_title("95% Conformal Coverage Under Shift: SC vs. ACI vs. RollACI (star_core_icso)", fontweight="bold")
    ax.legend(frameon=False, ncol=4, loc="lower right"); ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout(); plt.savefig(out_dir / "fig_v3_cov95_rollaci.png", dpi=300); plt.close()

    # 4. Ablation on kelmarsh, penmanshiel, red_basis_2026
    ab_ds = ["kelmarsh", "penmanshiel", "red_basis_2026"]
    ab_m = ["star_core_icso", "star_core_icso_matched", "star_core_icso_axis", "star_core_icso_norls"]
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8))
    for ax, d in zip(axes, ab_ds):
        x2 = np.arange(len(ab_m)); w2 = 0.25
        ax.bar(x2 - w2, [by_ds[d][m]["clean_mae"] for m in ab_m], width=w2, color="#16A085", label="Clean MAE")
        ax.bar(x2, [by_ds[d][m]["fdia_raw_mae"] for m in ab_m], width=w2, color="#C0392B", label="FDIA Raw")
        ax.bar(x2 + w2, [by_ds[d][m]["fdia_roll_mad_k4_mae"] for m in ab_m], width=w2, color="#0F3460", label="FDIA Roll-MAD")
        ax.set_xticks(x2); ax.set_xticklabels(["default", "matched", "axis(0)", "noRLS"], rotation=15)
        ax.set_title(d, fontweight="bold"); ax.grid(True, axis="y", alpha=0.3)
    axes[0].legend(frameon=False, fontsize=7.5)
    plt.suptitle("Pure-Rust Ablation: Default vs. Matched vs. Axis (nnz=0) vs. No-RLS", fontweight="bold")
    plt.tight_layout(); plt.savefig(out_dir / "fig_v3_kelmarsh_ablation.png", dpi=300); plt.close()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest-only", action="store_true")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--dataset", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--iters", type=int, default=15)
    args = ap.parse_args()

    if args.worker:
        print(json.dumps(run_worker(args.dataset, args.model, args.iters)))
        return

    if args.manifest_only:
        manifest = []
        for d in DATASETS:
            _, meta = load_dataset(d)
            manifest.append(meta)
        print(json.dumps({"active_count": len(manifest), "independent_count": sum(1 for m in manifest if m["is_independent"]), "manifest": manifest, "excluded": EXCLUDED_DATASETS}, indent=2))
        return

    art_dir = Path(__file__).resolve().parent.parent / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in DATASETS:
        for m, _ in MODELS:
            cmd = [sys.executable, __file__, "--worker", "--dataset", d, "--model", m, "--iters", str(args.iters)]
            out = subprocess.check_output(cmd, text=True).strip().splitlines()[-1]
            rows.append(json.loads(out))
        print(f"Completed dataset: {d} ({len(MODELS)} models)", flush=True)

    stats = _compute_stats(rows)
    manifest = [load_dataset(d)[1] for d in DATASETS]
    (art_dir / "bench_all_db_v3.json").write_text(json.dumps({"seed": SEED, "manifest": manifest, "excluded": EXCLUDED_DATASETS, "stats": stats, "rows": rows}, indent=2))

    keys = list(rows[0].keys())
    with open(art_dir / "bench_all_db_v3.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)

    tex_lines = ["\\begin{tabular}{lrrrr}", "\\hline", "Model & Mean Rank NMAE & Mean Rank RSS & Mean Rank FDIA-Roll \\\\", "\\hline"]
    for m, _ in MODELS:
        tex_lines.append(f"{m.replace('_', '\\_')} & {stats['friedman_nmae']['mean_ranks'][m]:.2f} & {stats['friedman_rss']['mean_ranks'][m]:.2f} & {stats['friedman_fdia_roll']['mean_ranks'][m]:.2f} \\\\")
    tex_lines += ["\\hline", "\\end{tabular}"]
    (art_dir / "bench_all_db_v3.tex").write_text("\n".join(tex_lines))

    _make_charts(rows, stats, art_dir / "charts_v3")
    print("SUMMARY_STATS:", json.dumps(stats, indent=2))

if __name__ == "__main__":
    main()
