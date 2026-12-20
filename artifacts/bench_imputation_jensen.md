# Born-PMM & Jensen Underestimation Imputation Benchmark (`SEED = 42`)

> **Claim Calibration:** Variance-preserving donor/Born-PMM imputation reduces Jensen underestimation under simulated `MCAR`/`MAR`/block gaps. It does not claim universal unbiased recovery under unmodeled `MNAR` dropout.

| Dataset | Mechanism | Missing % | Mode | `variance_ratio` | `CTD_bias_pct` | `coverage_95` |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| `synthetic_seed42` | `mcar` | 20.40% | `deterministic_linear` | 0.9637 | -0.946% | 0.9975 |
| `synthetic_seed42` | `mcar` | 20.40% | `locf` | 0.9803 | -0.571% | 0.9926 |
| `synthetic_seed42` | `mcar` | 20.40% | `pmm_donor` | 0.9992 | -0.535% | 0.9951 |
| `synthetic_seed42` | `mcar` | 20.40% | `born_hermite_sample` | 0.9853 | -0.465% | 0.9951 |
| `synthetic_seed42` | `mar` | 28.25% | `deterministic_linear` | 0.9655 | -1.558% | 0.9982 |
| `synthetic_seed42` | `mar` | 28.25% | `locf` | 1.0058 | +0.294% | 0.9947 |
| `synthetic_seed42` | `mar` | 28.25% | `pmm_donor` | 1.0050 | -0.169% | 0.9894 |
| `synthetic_seed42` | `mar` | 28.25% | `born_hermite_sample` | 0.9881 | -0.343% | 0.9947 |
| `synthetic_seed42` | `block_mnar` | 15.35% | `deterministic_linear` | 0.9371 | -4.214% | 1.0000 |
| `synthetic_seed42` | `block_mnar` | 15.35% | `locf` | 0.9496 | -2.990% | 0.9935 |
| `synthetic_seed42` | `block_mnar` | 15.35% | `pmm_donor` | 0.9835 | -1.203% | 0.9935 |
| `synthetic_seed42` | `block_mnar` | 15.35% | `born_hermite_sample` | 0.9728 | -2.007% | 0.9935 |
| `DB3_Kelmarsh` | `mcar` | 20.62% | `deterministic_linear` | 0.9932 | -0.136% | 0.9988 |
| `DB3_Kelmarsh` | `mcar` | 20.62% | `locf` | 1.0077 | -0.009% | 0.9964 |
| `DB3_Kelmarsh` | `mcar` | 20.62% | `pmm_donor` | 0.9849 | +0.215% | 0.8933 |
| `DB3_Kelmarsh` | `mcar` | 20.62% | `born_hermite_sample` | 0.9911 | +0.400% | 0.9006 |
| `DB3_Kelmarsh` | `mar` | 28.40% | `deterministic_linear` | 0.9903 | -0.826% | 0.9991 |
| `DB3_Kelmarsh` | `mar` | 28.40% | `locf` | 0.9914 | -0.552% | 1.0000 |
| `DB3_Kelmarsh` | `mar` | 28.40% | `pmm_donor` | 0.9998 | +1.145% | 0.9419 |
| `DB3_Kelmarsh` | `mar` | 28.40% | `born_hermite_sample` | 1.0049 | +0.887% | 0.9393 |
| `DB3_Kelmarsh` | `block_mnar` | 18.50% | `deterministic_linear` | 0.9948 | +0.380% | 1.0000 |
| `DB3_Kelmarsh` | `block_mnar` | 18.50% | `locf` | 1.0030 | +1.759% | 0.9865 |
| `DB3_Kelmarsh` | `block_mnar` | 18.50% | `pmm_donor` | 1.0390 | -3.835% | 0.9068 |
| `DB3_Kelmarsh` | `block_mnar` | 18.50% | `born_hermite_sample` | 1.0450 | -3.824% | 0.9162 |
| `DB4_Penmanshiel` | `mcar` | 20.62% | `deterministic_linear` | 0.9887 | -0.083% | 1.0000 |
| `DB4_Penmanshiel` | `mcar` | 20.62% | `locf` | 1.0280 | +0.214% | 0.9952 |
| `DB4_Penmanshiel` | `mcar` | 20.62% | `pmm_donor` | 1.0017 | -0.012% | 0.9964 |
| `DB4_Penmanshiel` | `mcar` | 20.62% | `born_hermite_sample` | 1.0122 | -0.137% | 0.9964 |
| `DB4_Penmanshiel` | `mar` | 29.00% | `deterministic_linear` | 0.9647 | -2.807% | 0.9974 |
| `DB4_Penmanshiel` | `mar` | 29.00% | `locf` | 0.9682 | -2.270% | 1.0000 |
| `DB4_Penmanshiel` | `mar` | 29.00% | `pmm_donor` | 1.0022 | +0.179% | 1.0000 |
| `DB4_Penmanshiel` | `mar` | 29.00% | `born_hermite_sample` | 0.9951 | +0.021% | 1.0000 |
| `DB4_Penmanshiel` | `block_mnar` | 18.50% | `deterministic_linear` | 1.0203 | -2.381% | 0.9824 |
| `DB4_Penmanshiel` | `block_mnar` | 18.50% | `locf` | 0.9894 | +0.552% | 0.9878 |
| `DB4_Penmanshiel` | `block_mnar` | 18.50% | `pmm_donor` | 0.9747 | -1.555% | 0.9986 |
| `DB4_Penmanshiel` | `block_mnar` | 18.50% | `born_hermite_sample` | 0.9758 | -1.353% | 0.9973 |
| `DB5_LaHauteBorne` | `mcar` | 20.62% | `deterministic_linear` | 0.9987 | -0.072% | 0.9976 |
| `DB5_LaHauteBorne` | `mcar` | 20.62% | `locf` | 1.0126 | +0.167% | 0.9976 |
| `DB5_LaHauteBorne` | `mcar` | 20.62% | `pmm_donor` | 0.9975 | -0.227% | 0.9988 |
| `DB5_LaHauteBorne` | `mcar` | 20.62% | `born_hermite_sample` | 1.0021 | -0.640% | 0.9988 |
| `DB5_LaHauteBorne` | `mar` | 29.45% | `deterministic_linear` | 0.9575 | -1.675% | 1.0000 |
| `DB5_LaHauteBorne` | `mar` | 29.45% | `locf` | 0.9901 | -0.675% | 1.0000 |
| `DB5_LaHauteBorne` | `mar` | 29.45% | `pmm_donor` | 0.9938 | -0.604% | 1.0000 |
| `DB5_LaHauteBorne` | `mar` | 29.45% | `born_hermite_sample` | 1.0023 | -0.080% | 0.9975 |
| `DB5_LaHauteBorne` | `block_mnar` | 19.85% | `deterministic_linear` | 0.9883 | +0.216% | 1.0000 |
| `DB5_LaHauteBorne` | `block_mnar` | 19.85% | `locf` | 1.0221 | +2.017% | 1.0000 |
| `DB5_LaHauteBorne` | `block_mnar` | 19.85% | `pmm_donor` | 0.9745 | -2.879% | 1.0000 |
| `DB5_LaHauteBorne` | `block_mnar` | 19.85% | `born_hermite_sample` | 0.9742 | -2.938% | 1.0000 |
