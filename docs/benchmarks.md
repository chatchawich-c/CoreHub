# Ecosystem Benchmarks

All benchmarks execute in isolated subprocesses (`Peak RSS <= 150.0 MiB`) with fixed random seeds (`SEED = 42`).

--8<-- "artifacts/anemocore/summary_table.md"

--8<-- "artifacts/anemocore/smarteole_physical_table.md"

> **Throughput vs. Converged Physical Validation Note:** `bench_anemo.py` measures CI computational throughput (`MLUPS`) and step latency (`p50`/`p99`), whereas `validate_smarteole_wake_q1.py` runs `1,600` convective flush-through steps on a `96 x 48 x 40` domain (`12D x 6D x 5D`) with trilinear interpolation for converged out-of-sample physical accuracy.


--8<-- "artifacts/aetiocore/summary_table.md"

--8<-- "artifacts/stromacore/summary_table.md"

--8<-- "artifacts/invariacore/summary_table.md"

> **Memory Footprint Note (Peak RSS):**
> - **Standalone Engine Footprint (`28.86 – 30.13 MiB`):** Pure-Rust `*Core` execution in isolation, ~5x below the `150.0 MiB` budget.
> - **Comparative Harness Footprint (`196.1 – 281.7 MiB`):** Process-level Peak RSS of the Two-Tier comparative harness when co-loading Python baselines (`pandas`, `pyarrow`, `xgboost`, `lightgbm`, `catboost`, `ngboost`) in a single run.
