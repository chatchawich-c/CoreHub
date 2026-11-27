# Benchmark Dataset Catalog

All benchmarks follow a **Two-Tier Evaluation Protocol** with a **Zero-Duplication Data Policy** (Tier II datasets are read-only from their original local paths; CI environments without external files gracefully skip Tier II).

## AnemoCore (`10.5281/zenodo.24495520`)
| Dataset / Suite | Tier | DOI / Source | Rows | Key Features / Schema | Notes |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `Weibull-MLE` & `PowerCurve-Proxy` | Tier I (Synthetic) | `SEED=42` | 2,000 / 1,500 | `ws`, `turbulence`, `power_pu` | Warm-up=3, repeats=15 |
| `DB3_Kelmarsh_2021_2022.parquet` | Tier II (Real-World) | [`10.5281/zenodo.16807551`](https://doi.org/10.5281/zenodo.16807551) | 630,720 | `ws`, `power_kw`, `t_amb`, `pitch`, `rpm` | Sampled `max_rows=4000` |
| `DB4_Penmanshiel_2021_2022.parquet` | Tier II (Real-World) | [`10.5281/zenodo.5946808`](https://doi.org/10.5281/zenodo.5946808) | 1,471,680 | `ws`, `power_kw`, `t_amb`, `pitch`, `rpm` | Sampled `max_rows=4000` |
| `Cleaned 10-min Per-Unit SCADA` | Tier II (Real-World) | [`10.5281/zenodo.23646100`](https://doi.org/10.5281/zenodo.23646100) | — | `kelmarsh.csv`, `penmanshiel.csv`, `edp.csv` | Harmonized 3-farm |
| `SMARTEOLE Wake Steering (1-min)` | Tier II (Real-World) | [`10.5281/zenodo.7342466`](https://doi.org/10.5281/zenodo.7342466) | — | `SMARTEOLE_WakeSteering_SCADA_1minData.csv` | Wake steering & Lidar |

## AetioCore (`10.5281/zenodo.24568459`)
| Dataset / Suite | Tier | DOI / Source | Rows | Key Features / Schema | Notes |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `do(LX)-Intervention` | Tier I (Synthetic) | `SEED=42` | 1,500 | 6 Gaussian features, `do(X0 += 2.0)` | PLSc-SEM `conv=1e-6` |
| `Industry 4.0 Logistics Triads` | Tier II (Real-World) | [`10.17632/wwsxxbgxtw.2`](https://data.mendeley.com/datasets/wwsxxbgxtw/2) | — | `Original DataBase.csv` (numeric indicators) | Sampled `max_rows=3000` |
| `Extended IMF WEO Forecasts` | Tier II (Real-World) | [`10.17632/259h4x738v.1`](https://data.mendeley.com/datasets/259h4x738v/1) | — | `Extended_WEO_MFPD_Forecasts.xlsx` / `Outturns` | Macro causal proxy |
| `CAIR-CVD-2025` | Tier II (Real-World) | [`10.17632/d9scg7j8fp.1`](https://doi.org/10.17632/d9scg7j8fp.1) | 1,529 | `CVD Dataset.csv` (22 features) | Clinical tabular causal |

## StromaCore (`10.5281/zenodo.24572199`)
| Dataset / Suite | Tier | DOI / Source | Rows | Key Features / Schema | Notes |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `Oblique+OOD+ACI` | Tier I (Synthetic) | `SEED=42` | 1,500 | 10 features + Laplace OOD shift | Online ACI `alpha=0.1` |
| `ENTSO-E / Nordpool Prices` | Tier II (Real-World) | [`transparency.entsoe.eu`](https://transparency.entsoe.eu) | 17,520 | 85 bidding zones (`BZN|*`) | Sampled `max_rows=3000` |
| `EcoIrrigate Soil Moisture` | Tier II (Real-World) | [`10.17632/8x4v7yy3ds.1`](https://doi.org/10.17632/8x4v7yy3ds.1) | — | `kolkata_unified_dataset.csv` | Multi-sensor IoT |
| `customer_features (Gold ETL)` | Tier II (Real-World) | [`10.17632/krt74v58kt.1`](https://data.mendeley.com/datasets/krt74v58kt/1) | — | `customer_features.csv` (625 KB) | E-commerce tabular |

## InvariaCore (`10.5281/zenodo.24570209`)
| Dataset / Suite | Tier | DOI / Source | Rows | Key Features / Schema | Notes |
| :--- | :--- | :--- | :---: | :--- | :--- |
| `StealthID+HeavyUser` | Tier I (Synthetic) | `SEED=42` | 1,600 | 20% Pos, 25% Heavy Neg, 55% Normal | `H1`, `adv_payoff` in `[0,1]` |
| `CARE Wind Farm A Anomalies` | Tier II (Real-World) | [`10.5281/zenodo.10958774`](https://doi.org/10.5281/zenodo.10958774) | 1,196,747 | `wind_speed_3_avg`, `power_30_avg`, `delta_T_bearing_oil`, `thermal_stress_ratio`, `status_type_id` | Sampled `max_rows=4000` |
| `DB5_LaHauteBorne_2014_2015.parquet` | Tier II (Real-World) | [`10.17632/vmyg4yp3s8.2`](https://doi.org/10.17632/vmyg4yp3s8.2) | 335,058 | `ws`, `power_kw`, `t_bearing`, `t_oil`, `is_fault` | Shaft failure R80721 |
| `RED-BASIS-2026 (.jsonl)` | Tier II (Real-World) | [`10.5281/zenodo.21211414`](https://doi.org/10.5281/zenodo.21211414) | — | OKX BTC/ETH/SOL spot-perp basis | Skips 1,004 blank rows; 2026-06-29 shift |
| `Wild Fire Samen Meten API` | Tier II (Real-World) | [`10.21945/ff07401a-5945-4d80-96bd-b90e3e4fe573`](https://doi.org/10.21945/ff07401a-5945-4d80-96bd-b90e3e4fe573) | — | `sensor_data_2026-04-29.csv` | Environmental sensor |
