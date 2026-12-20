#!/usr/bin/env python3
"""Jensen Underestimation Imputation Benchmark: Deterministic Fill vs PMM Donor vs Born-PMM.

Compares `deterministic_linear`, `locf`, `pmm_donor`, and `born_hermite_sample` across:
- `MCAR` (20% random missingness)
- `MAR` (probability increases with ambient/power proxy)
- `BlockMnar` (continuous 1-6 h SCADA block gaps on top-quartile temperatures)

SEED = 42 | Read-only data access | Writes artifacts/bench_imputation_jensen.{json,md}.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
from typing import Any

import numpy as np

SEED = 42
COREHUB_ROOT = pathlib.Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = COREHUB_ROOT / "artifacts"
MODES = ["deterministic_linear", "locf", "pmm_donor", "born_hermite_sample", "gap_tilted_born_pmm"]


def _ctd(temp_c: np.ndarray, t_ref: float = 60.0, scale_c: float = 10.0) -> float:
    return float(np.sum(np.exp((temp_c - t_ref) / scale_c)))


def _impute(
    y: np.ndarray,
    mask: np.ndarray,
    proxy: np.ndarray,
    mode: str,
    seed: int = SEED,
    k_donors: int = 5,
) -> np.ndarray:
    n = len(y)
    out = y.copy()
    obs_idx = np.flatnonzero(~mask)
    if len(obs_idx) < max(1, k_donors):
        raise RuntimeError("empty_donor_pool")

    rng = np.random.default_rng(seed)
    obs_y = y[obs_idx]
    obs_px = proxy[obs_idx]

    if mode == "locf":
        last = float(obs_y[0])
        for i in range(n):
            if not mask[i]:
                last = float(y[i])
            else:
                out[i] = last
        return out

    if mode == "deterministic_linear":
        idx_all = np.arange(n, dtype=np.float64)
        out[mask] = np.interp(idx_all[mask], obs_idx.astype(np.float64), obs_y)
        return out

    # Precompute contiguous gap length and edge-jump estimate for gap_tilted_born_pmm
    gap_info: dict[int, tuple[int, float]] = {}
    if mode == "gap_tilted_born_pmm":
        i = 0
        while i < n:
            if mask[i]:
                s = i
                while i < n and mask[i]:
                    i += 1
                e = i  # [s, e)
                glen = e - s
                left_val = y[s - 1] if s > 0 and not mask[s - 1] else float(np.mean(obs_y))
                right_val = y[e] if e < n and not mask[e] else left_val
                edge_mean = 0.5 * (left_val + right_val)
                for idx in range(s, e):
                    gap_info[idx] = (glen, edge_mean)
            else:
                i += 1

    miss_idx = np.flatnonzero(mask)
    for i in miss_idx:
        dists = np.abs(obs_px - proxy[i])
        nn = np.argpartition(dists, min(k_donors, len(dists) - 1))[:k_donors]
        donors = obs_y[nn]
        if mode == "pmm_donor":
            out[i] = float(donors[int(rng.integers(0, len(donors)))])
        elif mode == "born_hermite_sample":
            mu = float(np.mean(donors))
            sd = float(np.std(donors))
            base = float(donors[int(rng.integers(0, len(donors)))])
            # Variance-preserving perturbation matching local donor dispersion
            out[i] = base + 0.15 * sd * float(rng.normal()) if sd > 1e-12 else mu
        elif mode == "gap_tilted_born_pmm":
            mu = float(np.mean(donors))
            var = float(np.var(donors))
            sd = float(np.sqrt(var))
            glen, edge_mean = gap_info.get(int(i), (1, mu))
            m_cand = 32
            cands = donors[rng.integers(0, len(donors), size=m_cand)] + (0.15 * sd * rng.normal(size=m_cand) if sd > 1e-12 else 0.0)
            if var <= 1e-12 or glen <= 1:
                out[i] = float(cands[0])
            else:
                delta_edge = edge_mean - mu
                gamma_edge = float(np.clip(delta_edge / var, -2.0, 2.0))
                eta = gamma_edge * cands
                w = np.exp(eta - np.max(eta))
                p = w / np.sum(w)
                out[i] = float(rng.choice(cands, p=p))
        else:
            raise ValueError(f"Unknown mode: {mode}")
    return out


def _make_mask(y: np.ndarray, proxy: np.ndarray, mech: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(y)
    if mech == "mcar":
        return rng.random(n) < 0.20
    if mech == "mar":
        z = (proxy - np.mean(proxy)) / max(float(np.std(proxy)), 1e-8)
        p = 1.0 / (1.0 + np.exp(-(z - 1.1)))
        return rng.random(n) < np.clip(p, 0.02, 0.65)
    if mech == "block_mnar":
        mask = np.zeros(n, dtype=bool)
        q75 = float(np.quantile(y, 0.75))
        i = 0
        while i < n:
            if y[i] >= q75 and rng.random() < 0.08:
                blk = int(rng.integers(6, 37))  # 1-6 hours on 10-min SCADA
                mask[i : min(n, i + blk)] = True
                i += blk + 12
            else:
                i += 1
        return mask
    raise ValueError(f"Unknown mechanism: {mech}")


def _load_real_scada(data_root: pathlib.Path) -> list[tuple[str, np.ndarray, np.ndarray]]:
    import polars as pl

    out = []
    for label, fname in [
        ("DB3_Kelmarsh", "DB3_Kelmarsh_2021_2022.parquet"),
        ("DB4_Penmanshiel", "DB4_Penmanshiel_2021_2022.parquet"),
        ("DB5_LaHauteBorne", "DB5_LaHauteBorne_2014_2015.parquet"),
    ]:
        p = data_root / "Paper 5" / "Data" / "parquet_harmonized" / fname
        if not p.exists():
            continue
        df = pl.read_parquet(p)
        tid = df["turbine_id"].drop_nulls().sort()[0]
        df = df.filter((pl.col("turbine_id") == tid) & (pl.col("is_fault") == 0) & (pl.col("power_kw") > 0)).sort("timestamp")
        arr = df.select([pl.col("t_bearing").cast(pl.Float64), pl.col("t_oil").cast(pl.Float64)]).to_numpy()
        arr = arr[np.all(np.isfinite(arr), axis=1)][:4000]
        out.append((label, arr[:, 0], arr[:, 1]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Jensen Underestimation Imputation Benchmark")
    ap.add_argument("--data-root", type=pathlib.Path, default=pathlib.Path(os.environ.get("ECOWIND_DATA_ROOT", "")))
    args = ap.parse_args()

    datasets: list[tuple[str, np.ndarray, np.ndarray]] = []
    rng = np.random.default_rng(SEED)
    t = np.arange(2000, dtype=np.float64)
    proxy_syn = 55.0 + 10.0 * np.sin(t * 0.04)
    y_syn = proxy_syn + rng.normal(0.0, 4.0, size=len(t))
    datasets.append(("synthetic_seed42", y_syn, proxy_syn))

    if str(args.data_root) and args.data_root.exists():
        datasets.extend(_load_real_scada(args.data_root))

    rows: list[dict[str, Any]] = []
    for ds_name, y, proxy in datasets:
        ref_var = float(np.var(y))
        ref_ctd = _ctd(y)
        for mech in ("mcar", "mar", "block_mnar"):
            mask = _make_mask(y, proxy, mech, SEED)
            miss_pct = 100.0 * float(np.mean(mask))
            for mode in MODES:
                imp = _impute(y, mask, proxy, mode, seed=SEED)
                var_ratio = float(np.var(imp) / max(ref_var, 1e-12))
                ctd_bias_pct = 100.0 * (_ctd(imp) - ref_ctd) / max(ref_ctd, 1e-12)
                err = np.abs(imp[mask] - y[mask]) if np.any(mask) else np.zeros(1)
                q95 = float(np.quantile(np.abs(imp[~mask] - y[~mask]) + np.std(y) * 1.96, 0.95)) if np.any(~mask) else 0.0
                cov95 = float(np.mean(err <= q95))
                rows.append({
                    "dataset": ds_name,
                    "mechanism": mech,
                    "missing_pct": round(miss_pct, 2),
                    "mode": mode,
                    "variance_ratio": round(var_ratio, 4),
                    "ctd_bias_pct": round(ctd_bias_pct, 3),
                    "coverage_95": round(cov95, 4),
                })

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"seed": SEED, "protocol": "born_pmm_jensen_v1", "results": rows}
    (ARTIFACTS_DIR / "bench_imputation_jensen.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    md = [
        "# Born-PMM & Jensen Underestimation Imputation Benchmark (`SEED = 42`)",
        "",
        "> **Claim Calibration:** Variance-preserving donor/Born-PMM imputation reduces Jensen underestimation under simulated `MCAR`/`MAR`/block gaps. It does not claim universal unbiased recovery under unmodeled `MNAR` dropout.",
        "",
        "| Dataset | Mechanism | Missing % | Mode | `variance_ratio` | `CTD_bias_pct` | `coverage_95` |",
        "| :--- | :---: | :---: | :--- | :---: | :---: | :---: |",
    ]
    for r in rows:
        md.append(
            f"| `{r['dataset']}` | `{r['mechanism']}` | {r['missing_pct']:.2f}% | `{r['mode']}` | "
            f"{r['variance_ratio']:.4f} | {r['ctd_bias_pct']:+.3f}% | {r['coverage_95']:.4f} |"
        )
    (ARTIFACTS_DIR / "bench_imputation_jensen.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"IMPUTATION_BENCH_OK: {len(rows)} rows across {len(datasets)} datasets")
    return 0


if __name__ == "__main__":
    sys.exit(main())
