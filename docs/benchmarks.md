# Ecosystem Benchmarks

All benchmarks execute in isolated subprocesses (`Peak RSS <= 150.0 MiB`) with fixed random seeds (`SEED = 42`).

--8<-- "artifacts/anemocore/summary_table.md"

--8<-- "artifacts/aetiocore/summary_table.md"

--8<-- "artifacts/stromacore/summary_table.md"

--8<-- "artifacts/invariacore/summary_table.md"

> **Memory Footprint Note (Peak RSS):**
> - **Standalone Engine Footprint (`28.86 – 30.13 MiB`):** Pure-Rust `*Core` execution in isolation, ~5x below the `150.0 MiB` budget.
> - **Comparative Harness Footprint (`196.1 – 281.7 MiB`):** Process-level Peak RSS of the Two-Tier comparative harness when co-loading Python baselines (`pandas`, `pyarrow`, `xgboost`, `lightgbm`, `catboost`, `ngboost`) in a single run.
