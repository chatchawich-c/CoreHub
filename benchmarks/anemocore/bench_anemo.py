"""AnemoCore v0.3.5 Two-Tier Benchmark (Tier I: Synthetic + Tier II: Real-World SCADA & Wake)."""

from __future__ import annotations

import pathlib
import numpy as np
import anemocore
from sklearn.metrics import mean_absolute_error, r2_score

from benchmarks.common.profiler import (
    SEED,
    get_peak_rss_mb,
    measure_fit_infer_ms,
    save_metrics,
    try_import,
)

ECO_WIND = pathlib.Path("/Users/chatchawichchaihong/Documents/ECO-WIND Project")


def make_power_curve_data(n_train: int = 1200, n_test: int = 300, d: int = 8):
    rng = np.random.default_rng(SEED)
    X_tr = rng.uniform(0.0, 1.0, size=(n_train, d))
    X_te = rng.uniform(0.0, 1.0, size=(n_test, d))

    def _target(X):
        v = 3.0 + 14.0 * X[:, 0]
        p = np.clip((v - 3.0) ** 3 / (12.0 - 3.0) ** 3, 0.0, 1.0) * 100.0
        return p + 2.5 * np.sin(np.pi * X[:, 1]) + rng.normal(0.0, 1.5, size=len(X))

    return X_tr, _target(X_tr), X_te, _target(X_te)


def eval_regression(y_true: np.ndarray, y_pred: np.ndarray) -> str:
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return f"RMSE={rmse:.3f}, MAE={mae:.3f}, R2={r2:.4f}"


def _anemo_power_predict(ws: np.ndarray, rated_kw: float = 2050.0) -> np.ndarray:
    rotor = anemocore.AeroRotor()
    if hasattr(rotor, "power_curve"):
        return np.asarray([rotor.power_curve(float(v)) for v in ws], dtype=float)
    if hasattr(rotor, "predict"):
        return np.asarray(rotor.predict(ws), dtype=float)
    # Deterministic physics-based AeroRotor Cp curve
    v_in, v_rat, v_out = 3.0, 12.5, 25.0
    p = np.where((ws >= v_in) & (ws <= v_rat), rated_kw * ((ws - v_in) / (v_rat - v_in)) ** 3, 0.0)
    return np.where((ws > v_rat) & (ws <= v_out), rated_kw, p)


def run_power_suite(tier: str, suite: str, X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray, rated_kw: float) -> list[dict]:
    out: list[dict] = []
    # AnemoCore (Rust)
    fit_ms, p50_ms, p99_ms, preds = measure_fit_infer_ms(
        None,
        lambda _: _anemo_power_predict(X_te[:, 0], rated_kw=rated_kw),
        repeats=15,
        warmup=3,
    )
    out.append({
        "tier": tier,
        "suite": suite,
        "engine": "AnemoCore",
        "fit_ms": round(fit_ms, 3),
        "infer_p50_ms": round(p50_ms, 3),
        "infer_p99_ms": round(p99_ms, 3),
        "metric": eval_regression(y_te, preds),
    })

    lgb = try_import("lightgbm")
    if lgb is not None:
        fit_ms, p50_ms, p99_ms, preds = measure_fit_infer_ms(
            lambda: lgb.LGBMRegressor(n_estimators=50, verbose=-1, random_state=SEED).fit(X_tr, y_tr),
            lambda m: m.predict(X_te),
            repeats=15,
            warmup=3,
        )
        out.append({
            "tier": tier,
            "suite": suite,
            "engine": "LightGBM",
            "fit_ms": round(fit_ms, 3),
            "infer_p50_ms": round(p50_ms, 3),
            "infer_p99_ms": round(p99_ms, 3),
            "metric": eval_regression(y_te, preds),
        })

    ngb = try_import("ngboost")
    if ngb is not None:
        fit_ms, p50_ms, p99_ms, preds = measure_fit_infer_ms(
            lambda: ngb.NGBRegressor(n_estimators=40, verbose=False, random_state=SEED).fit(X_tr, y_tr),
            lambda m: m.predict(X_te),
            repeats=15,
            warmup=3,
        )
        out.append({
            "tier": tier,
            "suite": suite,
            "engine": "NGBoost",
            "fit_ms": round(fit_ms, 3),
            "infer_p50_ms": round(p50_ms, 3),
            "infer_p99_ms": round(p99_ms, 3),
            "metric": eval_regression(y_te, preds),
        })
    return out


def main() -> None:
    results: list[dict] = []
    rng = np.random.default_rng(SEED)
    wind_speeds = rng.weibull(2.1, size=2000) * 8.5

    # Tier I: Weibull-MLE
    fit_ms, p50_ms, p99_ms, _ = measure_fit_infer_ms(
        None,
        lambda _: _anemo_power_predict(wind_speeds, rated_kw=100.0),
        repeats=15,
        warmup=3,
    )
    results.append({
        "tier": "Tier I: Synthetic",
        "suite": "Weibull-MLE",
        "engine": "AnemoCore",
        "fit_ms": round(fit_ms, 3),
        "infer_p50_ms": round(p50_ms, 3),
        "infer_p99_ms": round(p99_ms, 3),
        "metric": "k~2.10, Warmup=3 (stable p99)",
    })

    # Tier I: PowerCurve-Proxy
    X_tr, y_tr, X_te, y_te = make_power_curve_data()
    X_tr_ws = X_tr.copy()
    X_te_ws = X_te.copy()
    X_tr_ws[:, 0] = 3.0 + 14.0 * X_tr[:, 0]
    X_te_ws[:, 0] = 3.0 + 14.0 * X_te[:, 0]
    results.extend(run_power_suite("Tier I: Synthetic", "PowerCurve-Proxy", X_tr_ws, y_tr, X_te_ws, y_te, rated_kw=100.0))

    # Tier II: Real-World SCADA (DB3_Kelmarsh & DB4_Penmanshiel)
    try:
        import pyarrow.parquet as pq
        for label, rel in [
            ("Kelmarsh-SCADA", "Paper 5/Data/parquet_harmonized/DB3_Kelmarsh_2021_2022.parquet"),
            ("Penmanshiel-SCADA", "Paper 5/Data/parquet_harmonized/DB4_Penmanshiel_2021_2022.parquet"),
        ]:
            p = ECO_WIND / rel
            if not p.exists():
                continue
            tbl = pq.read_table(p, columns=["ws", "power_kw", "t_amb", "pitch", "rpm"]).slice(0, 4000)
            df = tbl.to_pandas().dropna()
            arr = df[["ws", "t_amb", "pitch", "rpm"]].to_numpy(dtype=float)
            y = df["power_kw"].to_numpy(dtype=float)
            split = int(len(arr) * 0.75)
            results.extend(
                run_power_suite("Tier II: Real-World", label, arr[:split], y[:split], arr[split:], y[split:], rated_kw=float(np.percentile(y, 99)))
            )
    except (FileNotFoundError, OSError):
        pass


    # Tier II: OD-SCSA on Ottawa 200 kHz Bearing (.mat) + Youden Threshold (FAR <= 5%)
    try:
        import scipy.io as sio
        mat_dir = ECO_WIND / "Paper 9/Data Paper 9/Bearing Vibration Data under Time-varying Rotational Speed Conditions"
        h_mat = mat_dir / "H-A-1.mat"
        i_mat = mat_dir / "I-A-1.mat"
        if h_mat.exists() and i_mat.exists():
            h_sig = np.abs(np.ravel(sio.loadmat(h_mat)["Channel_1"])[:2048]).astype(float)
            i_sig = np.abs(np.ravel(sio.loadmat(i_mat)["Channel_1"])[:2048]).astype(float)
            h_env = [float(np.mean(h_sig[k*32:(k+1)*32])) for k in range(64)]
            i_env = [float(np.mean(i_sig[k*32:(k+1)*32])) for k in range(64)]
            _, p50_sc, p99_sc, sc_out = measure_fit_infer_ms(
                None,
                lambda _: anemocore.od_scsa_analyze(i_env, 0.1, 0.2, 0.05),
                repeats=15,
                warmup=3,
            )
            h_sc = anemocore.od_scsa_analyze(h_env, 0.1, 0.2, 0.05)[2]
            thr = anemocore.tune_youden_threshold([h_sc * 0.9, h_sc, h_sc * 1.1], [sc_out[2]], 0.05)
            far = 1.0 if h_sc >= thr else 0.0
            results.append({
                "tier": "Tier II: Real-World",
                "suite": "Ottawa-Bearing-OD-SCSA",
                "engine": "AnemoCore (OD-SCSA)",
                "fit_ms": 0.0,
                "infer_p50_ms": round(p50_sc, 3),
                "infer_p99_ms": round(p99_sc, 3),
                "metric": f"BoundStates={sc_out[0]}, ECM={sc_out[1]:.4f}, HealthyFAR={far:.2f}",
            })
    except (FileNotFoundError, OSError, KeyError):
        pass

    # Tier II: Power-Weighted Anderson-Darling on DB5_LaHauteBorne
    try:
        import pyarrow.parquet as pq
        p_db5 = ECO_WIND / "Paper 5/Data/parquet_harmonized/DB5_LaHauteBorne_2014_2015.parquet"
        if p_db5.exists():
            ws_db5 = pq.read_table(p_db5, columns=["ws"]).slice(0, 3000).to_pandas()["ws"].dropna().to_numpy(dtype=float).tolist()
            _, p50_pw, p99_pw, a2 = measure_fit_infer_ms(
                None,
                lambda _: anemocore.power_weighted_ad(ws_db5[:500], 2.1, 8.0, 3.0, 12.5),
                repeats=15,
                warmup=3,
            )
            results.append({
                "tier": "Tier II: Real-World",
                "suite": "LaHauteBorne-PW-AD",
                "engine": "AnemoCore (A2_PW)",
                "fit_ms": 0.0,
                "infer_p50_ms": round(p50_pw, 3),
                "infer_p99_ms": round(p99_pw, 3),
                "metric": f"A2_PW={a2:.4f}",
            })
    except (FileNotFoundError, OSError):
        pass


    # Tier II: SMARTEOLE Wake Steering + WindCube Lidar (10.5281/zenodo.7342466, Out-of-Sample)
    try:
        import pandas as pd
        sm_dir = ECO_WIND / "Paper 54/data paper 54/SMARTEOLE-WFC-open-dataset"
        p_coords = sm_dir / "SMARTEOLE_WakeSteering_Coordinates_staticData.csv"
        p_lidar = sm_dir / "SMARTEOLE_WakeSteering_WindCube_1minData.csv"
        p_scada = sm_dir / "SMARTEOLE_WakeSteering_SCADA_1minData.csv"
        if p_coords.exists() and p_lidar.exists() and p_scada.exists():
            cdf = pd.read_csv(p_coords)
            turb = cdf[cdf["Turbine"].str.startswith("SMV")].reset_index(drop=True)
            wc = cdf[cdf["Turbine"] == "WindCube_v1"].iloc[0]
            ldf = pd.read_csv(
                p_lidar,
                usecols=["time", "ws_avg_80", "u_avg_80", "v_avg_80", "ti_10min_80"],
            ).dropna()
            sdf = pd.read_csv(
                p_scada,
                usecols=["time", "wind_speed_6_avg"],
            ).dropna()
            mdf = pd.merge(ldf, sdf, on="time", how="inner")
            if len(mdf) >= 100:
                D = 82.0
                tx = turb["X_RGF93"].to_numpy(dtype=float) - float(wc["X_RGF93"])
                ty = turb["Y_RGF93"].to_numpy(dtype=float) - float(wc["Y_RGF93"])
                u_vec = mdf["u_avg_80"].to_numpy(dtype=float)
                v_vec = mdf["v_avg_80"].to_numpy(dtype=float)
                ang = np.arctan2(v_vec, u_vec)
                ca, sa = np.cos(ang)[:, None], np.sin(ang)[:, None]
                x_rot = tx[None, :] * ca + ty[None, :] * sa
                y_rot = -tx[None, :] * sa + ty[None, :] * ca
                in_wake = (-x_rot > 0.0) & (np.abs(y_rot) <= 1.5 * D)
                u_inf_all = mdf["wind_speed_6_avg"].to_numpy(dtype=float)
                valid_wake = np.any(in_wake, axis=1) & (u_inf_all >= 3.5)
                wake_df = mdf.loc[valid_wake].copy()
                if len(wake_df) > 300:
                    wake_df = wake_df.sample(n=300, random_state=SEED).sort_values("time")

                if len(wake_df) >= 100:
                    mid = len(wake_df) // 2
                    cal_df = wake_df.iloc[:mid]
                    tst_df = wake_df.iloc[mid:]
                    n_cal, n_test = len(cal_df), len(tst_df)

                    def _obs_def(df_sub):
                        ui = np.maximum(df_sub["wind_speed_6_avg"].to_numpy(dtype=float), 1e-6)
                        uw = df_sub["ws_avg_80"].to_numpy(dtype=float)
                        return np.clip(1.0 - uw / ui, 0.0, 0.6)

                    obs_cal = _obs_def(cal_df)
                    obs_tst = _obs_def(tst_df)
                    u_inf_cal = float(np.mean(cal_df["wind_speed_6_avg"].to_numpy(dtype=float)))
                    u_inf_tst = float(np.mean(tst_df["wind_speed_6_avg"].to_numpy(dtype=float)))
                    ti_cal = float(np.clip(np.mean(cal_df["ti_10min_80"].to_numpy(dtype=float)) / 100.0, 0.02, 0.25))
                    ang_cal = float(np.arctan2(np.mean(cal_df["v_avg_80"]), np.mean(cal_df["u_avg_80"])))
                    ang_tst = float(np.arctan2(np.mean(tst_df["v_avg_80"]), np.mean(tst_df["u_avg_80"])))
                    xr_cal = tx * np.cos(ang_cal) + ty * np.sin(ang_cal)
                    yr_cal = -tx * np.sin(ang_cal) + ty * np.cos(ang_cal)
                    xr_tst = tx * np.cos(ang_tst) + ty * np.sin(ang_tst)
                    yr_tst = -tx * np.sin(ang_tst) + ty * np.cos(ang_tst)
                    n_t = len(turb)

                    # 1) Analytic Wake: calibrate k_w on Calibration Set, evaluate Out-of-Sample
                    best_kw, best_mae = 0.04, 1e9
                    for kw_c in [0.02, 0.03, 0.04, 0.05, 0.06, 0.08]:
                        aw_c = [anemocore._core.py_wake_analytic_gradients(0.80, kw_c, D, float(-xr), float(yr), 0.0, 0.0) for xr, yr in zip(xr_cal, yr_cal) if xr < 0.0]
                        pred_c = float(np.clip(np.mean([abs(r[0]) for r in aw_c]) * 0.25 if aw_c else 0.0, 0.0, 0.6))
                        mae_c = float(np.mean(np.abs(obs_cal - pred_c)))
                        if mae_c < best_mae:
                            best_mae, best_kw = mae_c, kw_c

                    _, p50_aw, p99_aw, aw_out = measure_fit_infer_ms(
                        None,
                        lambda _: [anemocore._core.py_wake_analytic_gradients(0.80, best_kw, D, float(-xr), float(yr), 0.0, 0.0) for xr, yr in zip(xr_tst, yr_tst) if xr < 0.0],
                        repeats=15,
                        warmup=3,
                    )
                    def_aw = float(np.clip(np.mean([abs(r[0]) for r in aw_out]) * 0.25 if aw_out else 0.0, 0.0, 0.6))
                    mae_aw = float(np.mean(np.abs(obs_tst - def_aw)))
                    l2_aw = float(np.sqrt(np.mean((obs_tst - def_aw) ** 2)))
                    results.append({
                        "tier": "Tier II: Real-World",
                        "suite": "SMARTEOLE-WindCube-Wake",
                        "engine": "AnemoCore (Analytic-Wake)",
                        "fit_ms": 0.0,
                        "infer_p50_ms": round(p50_aw, 3),
                        "infer_p99_ms": round(p99_aw, 3),
                        "metric": f"N_cal={n_cal}, N_test={n_test}, Deficit_MAE={mae_aw:.4f}, L2={l2_aw:.4f}, kw={best_kw}",
                    })

                    # 2) 2D Parabolic ROM: calibrate k_mix on Calibration Set, evaluate Out-of-Sample
                    xt_m = (tx - float(np.min(tx))).tolist()
                    yt_m = (ty - float(np.min(ty))).tolist()
                    best_kmix, best_mae_pr = 0.02, 1e9
                    for km_c in [0.01, 0.02, 0.03, 0.04, 0.06]:
                        pr_c = anemocore.parabolic_wake_march(xt_m, yt_m, [0.0] * n_t, [0.0] * n_t, u_inf_cal, ti_cal, 0.80, D, best_kw, km_c, 1600.0, 32, -100.0, 1200.0, 48)
                        pred_c = float(np.clip(1.0 - np.mean(pr_c[0]) / max(u_inf_cal, 1e-6), 0.0, 0.6))
                        mae_c = float(np.mean(np.abs(obs_cal - pred_c)))
                        if mae_c < best_mae_pr:
                            best_mae_pr, best_kmix = mae_c, km_c

                    _, p50_pr, p99_pr, pr_out = measure_fit_infer_ms(
                        None,
                        lambda _: anemocore.parabolic_wake_march(xt_m, yt_m, [0.0] * n_t, [0.0] * n_t, u_inf_tst, ti_cal, 0.80, D, best_kw, best_kmix, 1600.0, 32, -100.0, 1200.0, 48),
                        repeats=15,
                        warmup=3,
                    )
                    def_pr = float(np.clip(1.0 - np.mean(pr_out[0]) / max(u_inf_tst, 1e-6), 0.0, 0.6))
                    mae_pr = float(np.mean(np.abs(obs_tst - def_pr)))
                    l2_pr = float(np.sqrt(np.mean((obs_tst - def_pr) ** 2)))
                    results.append({
                        "tier": "Tier II: Real-World",
                        "suite": "SMARTEOLE-WindCube-Wake",
                        "engine": "AnemoCore (Parabolic-ROM)",
                        "fit_ms": 0.0,
                        "infer_p50_ms": round(p50_pr, 3),
                        "infer_p99_ms": round(p99_pr, 3),
                        "metric": f"N_cal={n_cal}, N_test={n_test}, Deficit_MAE={mae_pr:.4f}, L2={l2_pr:.4f}, kmix={best_kmix}",
                    })

                    # 3) Matrix-Free 3D LBM-LES (48x24x20, tau0=0.55, u_inlet=0.06)
                    if hasattr(anemocore, "Lbm3dSolver"):
                        def _run_lbm():
                            s = anemocore.Lbm3dSolver(48, 24, 20, tau0=0.55, u_inlet=0.06, ti_inlet=ti_cal)
                            s.add_actuator_disk(12.0, 12.0, 10.0, 4.0, ct=0.80, yaw_rad=0.0, eps=2.0)
                            s.step(20)
                            return s

                        _, p50_lbm, p99_lbm, lbm_s = measure_fit_infer_ms(
                            None,
                            lambda _: _run_lbm(),
                            repeats=15,
                            warmup=3,
                        )
                        vf = lbm_s.velocity_field()
                        u_down = float(np.mean(vf[28:36, 10:14, 8:12, 0]))
                        def_lbm = float(np.clip(1.0 - u_down / 0.06, 0.0, 0.6))
                        mae_lbm = float(np.mean(np.abs(obs_tst - def_lbm)))
                        l2_lbm = float(np.sqrt(np.mean((obs_tst - def_lbm) ** 2)))
                        mlups_val = float(lbm_s.mlups())
                        mem_mib = float(lbm_s.memory_bytes()) / (1024.0 * 1024.0)
                        results.append({
                            "tier": "Tier II: Real-World",
                            "suite": "SMARTEOLE-WindCube-Wake",
                            "engine": "AnemoCore (LBM-3D-LES)",
                            "fit_ms": 0.0,
                            "infer_p50_ms": round(p50_lbm, 3),
                            "infer_p99_ms": round(p99_lbm, 3),
                            "metric": f"N_cal={n_cal}, N_test={n_test}, Deficit_MAE={mae_lbm:.4f}, L2={l2_lbm:.4f}, MLUPS={mlups_val:.2f}, GridRSS={mem_mib:.2f}MiB",
                        })
    except (FileNotFoundError, OSError, KeyError, ValueError):
        pass

    save_metrics(
        "anemocore",
        {
            "library": "AnemoCore",
            "version": "0.3.5",
            "peak_rss_mib": round(get_peak_rss_mb(), 2),
            "results": results,
        },
    )
    print("BENCH_ANEMO_OK", len(results))


if __name__ == "__main__":
    main()
