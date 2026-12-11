| Spoke | Version | Peak RSS | Zenodo DOI | Z3 Verification |
| :--- | :--- | :--- | :--- | :--- |
| [anemocore](https://chatchawich-c.github.io/AnemoCore) | `v0.3.5` | `353.1 MiB` | `10.5281/zenodo.24495520` | `PASS` |
| [aetiocore](https://chatchawich-c.github.io/AetioCore) | `v0.1.6` | `195.9 MiB` | `10.5281/zenodo.24568459` | `PASS` |
| [stromacore](https://chatchawich-c.github.io/StromaCore) | `v0.1.2` | `241.7 MiB` | `10.5281/zenodo.24572199` | `PASS` |
| [invariacore](https://chatchawich-c.github.io/InvariaCore) | `v0.2.2` | `284.1 MiB` | `10.5281/zenodo.24570209` | `PASS` |

> **Peak RSS Note:** **Standalone Engine Footprint (`28.86 – 30.13 MiB`)** reflects pure-Rust `*Core` execution (5x below the `150.0 MiB` budget), whereas **Comparative Harness Footprint (`196.1 – 281.7 MiB`)** reflects process-level Peak RSS when co-loading Python baselines (`pandas`, `pyarrow`, `xgboost`, `lightgbm`, `catboost`, `ngboost`) in the same Two-Tier comparative harness.
