# Track B & C Companion Benchmark v3 (SEED=42)

## Track B: CMS Vibration & Signal

- **ottawa_healthy** (`H-A-1.mat`): MODWT_DB4 `p50=4.261 ms`, SCSA_256 `p50=0.042 ms`, SciPy+FFT `p50=3.896 ms` | `core-wavelet::lifting_int`: [RUST-ONLY: no PyO3 binding in anemocore 0.3.7]
- **ottawa_fault** (`I-A-1.mat`): MODWT_DB4 `p50=7.701 ms`, SCSA_256 `p50=0.029 ms`, SciPy+FFT `p50=5.046 ms` | `core-wavelet::lifting_int`: [RUST-ONLY: no PyO3 binding in anemocore 0.3.7]
- **floating_5mw** (`EC1.mat:FC1_R`): MODWT_DB4 `p50=4.829 ms`, SCSA_256 `p50=0.029 ms`, SciPy+FFT `p50=4.358 ms` | `core-wavelet::lifting_int`: [RUST-ONLY: no PyO3 binding in anemocore 0.3.7]
- **mixed_fault** (`BF_1200.csv`): MODWT_DB4 `p50=5.188 ms`, SCSA_256 `p50=0.029 ms`, SciPy+FFT `p50=3.193 ms` | `core-wavelet::lifting_int`: [RUST-ONLY: no PyO3 binding in anemocore 0.3.7]
- **multisensor_gearbox** (`AN10.csv`): MODWT_DB4 `p50=4.490 ms`, SCSA_256 `p50=0.029 ms`, SciPy+FFT `p50=3.302 ms` | `core-wavelet::lifting_int`: [RUST-ONLY: no PyO3 binding in anemocore 0.3.7]
- **tacholess_cmmno** (`data_CMMNO2014.csv`): MODWT_DB4 `p50=4.128 ms`, SCSA_256 `p50=0.029 ms`, SciPy+FFT `p50=3.406 ms` | `core-wavelet::lifting_int`: [RUST-ONLY: no PyO3 binding in anemocore 0.3.7]

## Track C: Cross-Sectional SEM (`aetiocore_sem 0.1.8`)

- **industry4_sem** (`N=350`): `fit_pls_f64=8.06 ms` (converged=True), `discover_rank_dag=252.55 ms` (split Jaccard=0.000)
- **role_playing_sem** (`N=279`): `fit_pls_f64=0.17 ms` (converged=True), `discover_rank_dag=248.44 ms` (split Jaccard=0.000)

## Track C: Tabular Classification

- **cair_cvd_2025** (`N=1529`, pos_rate=0.476): XGB AUROC=0.7099, LGBM=0.7047, CatBoost=0.7205, HistGBDT=0.7028
- **customer_churn** (`N=5878`, pos_rate=0.445): XGB AUROC=1.0000, LGBM=0.9999, CatBoost=0.9999, HistGBDT=0.9998
## Follow-up Checks
-  features (10): ['Recency', 'Frequency', 'Monetary', 'AvgOrderValue', 'TotalItems', 'UniqueProducts', 'TotalOrders', 'CustomerLifespanDays', 'AvgQuantityPerOrder', 'AvgPricePerItem']
- Top-5 XGB importance: [('Recency', 0.7380223274230957), ('Frequency', 0.2384745478630066), ('Monetary', 0.008208632469177246), ('CustomerLifespanDays', 0.0063294535502791405), ('UniqueProducts', 0.003085887525230646)]
- SEM edges: {'industry4_sem': {'full_edges': 0, 'half_a_edges': 0, 'half_b_edges': 0, 'split_jaccard': 0.0}, 'role_playing_sem': {'full_edges': 0, 'half_a_edges': 0, 'half_b_edges': 0, 'split_jaccard': 0.0}}
- Track B isolated RSS (): 32.34 MiB (vs 368.0 MiB with polars+scipy)
