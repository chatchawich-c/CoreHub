#!/usr/bin/env python3
"""Companion Benchmark Suite v3: Track B (CMS Vibration/Signal) & Track C (SEM, Classification, WEO Audit)."""
from __future__ import annotations
import json, math, resource, sys, time, zipfile, xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any
import numpy as np

SEED = 42
ECO_BASE = Path("/Users/chatchawichchaihong/Documents/ECO-WIND Project")
DAT_BASE = Path("/Users/chatchawichchaihong/Documents/AetioCore/Data for Benchmark Gallery")
ART_DIR = Path(__file__).resolve().parent.parent / "artifacts"

def _peak_rss_mib() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw / (1024.0 * 1024.0) if sys.platform == "darwin" else raw / 1024.0

def _bench_fn(fn, iters: int = 15) -> tuple[float, float, Any]:
    for _ in range(3):
        out = fn()
    lats = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn()
        lats.append((time.perf_counter() - t0) * 1000.0)
    return float(np.percentile(lats, 50)), float(np.percentile(lats, 99)), out

def _load_track_b_signals(n_samples: int = 16384) -> list[tuple[str, np.ndarray, str]]:
    import polars as pl, scipy.io as sio
    p9 = ECO_BASE / "Paper 9/Data Paper 9"
    sigs = []
    # 1. Ottawa Healthy & Fault
    ott_dir = p9 / "Bearing Vibration Data under Time-varying Rotational Speed Conditions"
    h_file = sorted(ott_dir.rglob("H-*.mat"))[0]
    f_file = sorted(ott_dir.rglob("I-*.mat"))[0]
    for tag, fp in [("ottawa_healthy", h_file), ("ottawa_fault", f_file)]:
        arr = np.asarray(sio.loadmat(fp)["Channel_1"], dtype=np.float64).ravel()
        sigs.append((tag, np.ascontiguousarray(arr[:n_samples]), fp.name))
    # 2. 5 MW Floating WT
    ec1 = p9 / "Bearings damage dataset for the 5 MW reference drivetrain on spar type floating wind turbine/EC1.mat"
    arr_ec = np.asarray(sio.loadmat(ec1)["FC1_R"], dtype=np.float64).ravel()
    sigs.append(("floating_5mw", np.ascontiguousarray(arr_ec[:n_samples]), "EC1.mat:FC1_R"))
    # 3. Mixed Fault
    mf_file = sorted((p9 / "Mixed fault dataset of bearings and gearboxes unde").rglob("BF_*.csv"))[0]
    df_mf = pl.scan_csv(str(mf_file), separator=";", ignore_errors=True).select("CH 1").drop_nulls().head(n_samples).collect()
    sigs.append(("mixed_fault", np.ascontiguousarray(df_mf["CH 1"].to_numpy(), dtype=np.float64), mf_file.name))
    # 4. Multisensor Gearbox
    ms_file = sorted((p9 / "Multisensor Vibration-Based Wind Turbine Gearbox A").rglob("AN*.csv"))[0]
    df_ms = pl.scan_csv(str(ms_file), ignore_errors=True).drop_nulls().head(n_samples).collect()
    num_c = [c for c, dt in df_ms.schema.items() if dt.is_numeric()][0]
    sigs.append(("multisensor_gearbox", np.ascontiguousarray(df_ms[num_c].to_numpy(), dtype=np.float64), ms_file.name))
    # 5. Tacholess
    tl_file = p9 / "Data for Review and comparison of tacholess instantaneous speed estimation methods on experimental vibration data-Data sets and speed results MSSP review paper/data_CMMNO2014.csv"
    df_tl = pl.scan_csv(str(tl_file), has_header=False, ignore_errors=True).drop_nulls().head(n_samples).collect()
    sigs.append(("tacholess_cmmno", np.ascontiguousarray(df_tl[:, 0].to_numpy(), dtype=np.float64), tl_file.name))
    return sigs

def run_track_b() -> dict[str, Any]:
    import anemocore, scipy.signal as sps
    sigs = _load_track_b_signals(16384)
    results = []
    for name, sig, src in sigs:
        sig = (sig - np.mean(sig)) / max(float(np.std(sig)), 1e-8)
        n = len(sig)
        # 1. AnemoCore MODWT DB4
        p50_m, p99_m, modwt_out = _bench_fn(lambda: anemocore.py_causal_modwt_db4(sig, levels=4))
        # 2. AnemoCore SCSA (N=256 window)
        sig256 = np.ascontiguousarray(sig[:256])
        p50_s, p99_s, scsa_out = _bench_fn(lambda: anemocore.od_scsa_analyze(sig256, 0.05, 1.0, 1e-6))
        # 3. SciPy Welch + NumPy FFT baseline
        def _sp_fft():
            f, psd = sps.welch(sig, fs=1.0, nperseg=min(1024, n))
            sp = np.fft.rfft(sig)
            return float(np.sum(np.abs(sp) ** 2) / n)
        p50_f, p99_f, _ = _bench_fn(_sp_fft)
        e_in = float(np.sum(sig ** 2))
        sp = np.fft.rfft(sig)
        e_fft = float((np.abs(sp[0])**2 + 2.0 * np.sum(np.abs(sp[1:-1])**2) + np.abs(sp[-1])**2) / n)
        results.append({
            "dataset": name, "source": src, "n_samples": n,
            "anemocore_modwt_db4": {"p50_ms": p50_m, "p99_ms": p99_m, "throughput_sps": n / (p50_m / 1000.0)},
            "anemocore_od_scsa_256": {"p50_ms": p50_s, "p99_ms": p99_s, "throughput_sps": 256.0 / (p50_s / 1000.0)},
            "scipy_welch_rfft": {"p50_ms": p50_f, "p99_ms": p99_f, "throughput_sps": n / (p50_f / 1000.0), "parseval_rel_err": abs(e_in - e_fft) / max(e_in, 1e-12)},
            "core_wavelet_lifting_int": "[RUST-ONLY: no PyO3 binding in anemocore 0.3.7]",
            "peak_rss_mib": _peak_rss_mib(),
        })
    return {"track_b_signals": results}

def _read_xlsx_rows(path: Path, max_rows: int = 500) -> list[list[str]]:
    with zipfile.ZipFile(path) as z:
        sst = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root.findall("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}si"):
                sst.append("".join(t.text or "" for t in si.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")))
        ws = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
        ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
        out = []
        for row in ws.findall(f".//{ns}row")[:max_rows]:
            vals = []
            for c in row.findall(f"{ns}c"):
                v = c.find(f"{ns}v")
                vals.append((sst[int(v.text)] if c.attrib.get("t") == "s" else v.text) if v is not None else "")
            if any(x != "" for x in vals):
                out.append(vals)
        return out

def run_track_c_sem() -> list[dict[str, Any]]:
    import aetiocore_sem as asem, polars as pl
    out = []
    # 1. Industry 4.0 (Original DataBase.csv, ;-delimited)
    p_ind = DAT_BASE / "The Effects of Industry 4.0 Technologies on Relational Performance. the Mediating Role of Supply Chain Emergence in the Transitive Logistics Service Triads/Original DataBase.csv"
    df_ind = pl.read_csv(str(p_ind), separator=";", ignore_errors=True)
    cols_ind = [c.strip() for c in ["RPBS1", "RPBS2", "RPBS3", "RPBS4", "RPBC1", "RPBC2", "RPBC3", "RPBC4"]]
    df_ind = df_ind.rename({c: c.strip() for c in df_ind.columns}).select(cols_ind).drop_nulls()
    mat_ind = np.ascontiguousarray(df_ind.to_numpy(), dtype=np.float64)
    formula_ind = "F1 =~ RPBS1 + RPBS2 + RPBS3 + RPBS4\nF2 =~ RPBC1 + RPBC2 + RPBC3 + RPBC4\nF2 ~ F1"
    t0 = time.perf_counter()
    res_ind = asem.fit_pls_f64(formula_ind, mat_ind, cols_ind)
    ms_pls_ind = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    dag_ind = asem.discover_rank_dag(mat_ind)
    ms_dag_ind = (time.perf_counter() - t1) * 1000.0
    half = len(mat_ind) // 2
    dag_h1, dag_h2 = asem.discover_rank_dag(mat_ind[:half]), asem.discover_rank_dag(mat_ind[half:])
    e1, e2 = set(tuple(e[:2]) for e in getattr(dag_h1, "edges", [])), set(tuple(e[:2]) for e in getattr(dag_h2, "edges", []))
    jacc_ind = len(e1 & e2) / max(len(e1 | e2), 1)
    out.append({"dataset": "industry4_sem", "n_rows": len(mat_ind), "n_cols": len(cols_ind), "pls_ms": ms_pls_ind, "converged": bool(getattr(res_ind, "converged", True)), "dag_ms": ms_dag_ind, "dag_split_jaccard": jacc_ind, "peak_rss_mib": _peak_rss_mib()})

    # 2. Role-playing (Dataset.xlsx, IPIP_1-10)
    rows_rp = _read_xlsx_rows(DAT_BASE / "A cross-sectional survey dataset on Role-playing,/Dataset.xlsx", max_rows=1000)
    hdr = rows_rp[0]
    ipip_cols = [f"IPIP_{i}" for i in range(1, 11)]
    idxs = [hdr.index(c) for c in ipip_cols]
    mat_rp = []
    for r in rows_rp[1:]:
        try:
            vals = [float(r[i]) for i in idxs]
            if all(np.isfinite(vals)): mat_rp.append(vals)
        except Exception:
            continue
    mat_rp = np.ascontiguousarray(mat_rp, dtype=np.float64)
    formula_rp = "A =~ IPIP_1 + IPIP_2 + IPIP_3 + IPIP_4 + IPIP_5\nB =~ IPIP_6 + IPIP_7 + IPIP_8 + IPIP_9 + IPIP_10\nB ~ A"
    t0 = time.perf_counter()
    res_rp = asem.fit_pls_f64(formula_rp, mat_rp, ipip_cols)
    ms_pls_rp = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    dag_rp = asem.discover_rank_dag(mat_rp)
    ms_dag_rp = (time.perf_counter() - t1) * 1000.0
    h_rp = len(mat_rp) // 2
    d1, d2 = asem.discover_rank_dag(mat_rp[:h_rp]), asem.discover_rank_dag(mat_rp[h_rp:])
    er1, er2 = set(tuple(e[:2]) for e in getattr(d1, "edges", [])), set(tuple(e[:2]) for e in getattr(d2, "edges", []))
    jacc_rp = len(er1 & er2) / max(len(er1 | er2), 1)
    out.append({"dataset": "role_playing_sem", "n_rows": len(mat_rp), "n_cols": len(ipip_cols), "pls_ms": ms_pls_rp, "converged": bool(getattr(res_rp, "converged", True)), "dag_ms": ms_dag_rp, "dag_split_jaccard": jacc_rp, "peak_rss_mib": _peak_rss_mib()})
    return out

def run_track_c_cls() -> list[dict[str, Any]]:
    import polars as pl
    from sklearn.model_selection import StratifiedShuffleSplit
    from sklearn.metrics import roc_auc_score, log_loss
    import xgboost as xgb, lightgbm as lgb
    from catboost import CatBoostClassifier
    from sklearn.ensemble import HistGradientBoostingClassifier

    datasets = []
    # 1. CAIR-CVD-2025 (binary: HIGH vs rest)
    df_cvd = pl.read_csv(str(DAT_BASE / "CAIR-CVD-2025 An Extensive Cardiovascular Disease Risk Assessment Dataset from Bangladesh/CVD Dataset.csv"), infer_schema_length=10000, ignore_errors=True)
    y_cvd = (df_cvd["CVD Risk Level"] == "HIGH").cast(pl.Int32).to_numpy()
    num_cvd = [c for c, dt in df_cvd.schema.items() if dt.is_numeric()]
    x_cvd = df_cvd.select(num_cvd).fill_null(0.0).to_numpy().astype(np.float64)
    datasets.append(("cair_cvd_2025", x_cvd, y_cvd, {"pos_rate": float(np.mean(y_cvd)), "target": "CVD Risk Level == HIGH"}))

    # 2. customer_features.csv (binary: ChurnLabel)
    df_cu = pl.read_csv(str(DAT_BASE / "customer_features/customer_features.csv"), infer_schema_length=10000, ignore_errors=True)
    y_cu = df_cu["ChurnLabel"].cast(pl.Int32).to_numpy()
    num_cu = [c for c, dt in df_cu.schema.items() if dt.is_numeric() and c not in ("CustomerID", "ChurnLabel")]
    x_cu = df_cu.select(num_cu).fill_null(0.0).to_numpy().astype(np.float64)
    datasets.append(("customer_churn", x_cu, y_cu, {"pos_rate": float(np.mean(y_cu)), "target": "ChurnLabel"}))

    out = []
    for ds_name, x, y, meta in datasets:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
        tr_idx, te_idx = next(sss.split(x, y))
        x_tr, y_tr, x_te, y_te = x[tr_idx], y[tr_idx], x[te_idx], y[te_idx]
        clfs = [
            ("xgboost_3_4_1", lambda: xgb.XGBClassifier(n_estimators=60, max_depth=4, learning_rate=0.1, random_state=SEED, n_jobs=1, eval_metric="logloss")),
            ("lightgbm_4_7_0", lambda: lgb.LGBMClassifier(n_estimators=60, max_depth=4, learning_rate=0.1, random_state=SEED, n_jobs=1, verbose=-1)),
            ("catboost_1_2_10", lambda: CatBoostClassifier(iterations=60, depth=4, learning_rate=0.1, random_seed=SEED, thread_count=1, verbose=0, allow_writing_files=False)),
            ("sklearn_hist_gbdt", lambda: HistGradientBoostingClassifier(max_iter=60, max_depth=4, random_state=SEED)),
        ]
        scores = {}
        for m_name, mk in clfs:
            m = mk(); t0 = time.perf_counter(); m.fit(x_tr, y_tr)
            prob = np.clip(m.predict_proba(x_te)[:, 1], 1e-6, 1.0 - 1e-6)
            scores[m_name] = {"auroc": float(roc_auc_score(y_te, prob)), "logloss": float(log_loss(y_te, prob)), "fit_ms": (time.perf_counter() - t0) * 1000.0}
        scores["aetiocore_sem_and_invariacore"] = "[NOT-APPLICABLE: SEM/Physics-only, no binary classification head]"
        out.append({"dataset": ds_name, "n_rows": len(y), "n_features": x.shape[1], "meta": meta, "models": scores, "peak_rss_mib": _peak_rss_mib()})
    return out

def audit_weo() -> dict[str, Any]:
    weo_dir = DAT_BASE / "Extended IMF WEO Macroeconomic Forecasts and Real"
    out = {}
    for fn in ["Extended_WEO_MFPD_Outturns.xlsx", "Extended_WEO_MFPD_Forecasts.xlsx"]:
        rows = _read_xlsx_rows(weo_dir / fn, max_rows=30)
        years = sorted({int(r[0]) for r in rows if r and r[0].isdigit()})
        out[fn] = {"non_empty_sample_rows": len(rows), "first_non_empty_row": rows[0][:8] if rows else [], "sample_years_col0": years[:10]}
    return out

def main():
    ART_DIR.mkdir(parents=True, exist_ok=True)
    res = {"seed": SEED, **run_track_b(), "track_c_sem": run_track_c_sem(), "track_c_classification": run_track_c_cls(), "track_c_weo_audit": audit_weo()}
    (ART_DIR / "bench_track_bc_v3.json").write_text(json.dumps(res, indent=2))
    md = ["# Track B & C Companion Benchmark v3 (SEED=42)\n", "## Track B: CMS Vibration & Signal\n"]
    for r in res["track_b_signals"]:
        md.append(f"- **{r['dataset']}** (`{r['source']}`): MODWT_DB4 `p50={r['anemocore_modwt_db4']['p50_ms']:.3f} ms`, SCSA_256 `p50={r['anemocore_od_scsa_256']['p50_ms']:.3f} ms`, SciPy+FFT `p50={r['scipy_welch_rfft']['p50_ms']:.3f} ms` | `core-wavelet::lifting_int`: {r['core_wavelet_lifting_int']}")
    md.append("\n## Track C: Cross-Sectional SEM (`aetiocore_sem 0.1.8`)\n")
    for r in res["track_c_sem"]:
        md.append(f"- **{r['dataset']}** (`N={r['n_rows']}`): `fit_pls_f64={r['pls_ms']:.2f} ms` (converged={r['converged']}), `discover_rank_dag={r['dag_ms']:.2f} ms` (split Jaccard={r['dag_split_jaccard']:.3f})")
    md.append("\n## Track C: Tabular Classification\n")
    for r in res["track_c_classification"]:
        md.append(f"- **{r['dataset']}** (`N={r['n_rows']}`, pos_rate={r['meta']['pos_rate']:.3f}): XGB AUROC={r['models']['xgboost_3_4_1']['auroc']:.4f}, LGBM={r['models']['lightgbm_4_7_0']['auroc']:.4f}, CatBoost={r['models']['catboost_1_2_10']['auroc']:.4f}, HistGBDT={r['models']['sklearn_hist_gbdt']['auroc']:.4f}")
    (ART_DIR / "bench_track_bc_v3.md").write_text("\n".join(md))
    print(json.dumps(res, indent=2))

if __name__ == "__main__":
    main()
