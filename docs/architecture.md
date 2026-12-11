# `*Core Standard v1.0` Architecture

All four spoke repositories share a unified workspace layout, build profile (`opt-level = 3`, `lto = true`, `codegen-units = 1`, `strip = true`), `cp39-abi3` wheel packaging (`< 5 MiB`), Peak RSS budget (`<= 150.0 MiB`), and formal `CertificateEmitter` trait (`emit_smt2()` / `emit_lean4()`).

- **Spoke 1 — [AnemoCore](https://chatchawich-c.github.io/AnemoCore)** (`v0.3.5`): Pure-Rust `#![no_std]` wind resource assessment, wake gradients, tribology, and KAM-VSG grid control.
- **Spoke 2 — [AetioCore](https://chatchawich-c.github.io/AetioCore)** (`v0.1.6`): Structural Equation Modeling (`aetiocore-sem`) and White-Box Causal DL (`aetiocore-sem-dl`).
- **Spoke 3 — [StromaCore](https://chatchawich-c.github.io/StromaCore)** (`v0.1.2`): 4-Stratum Tabular & Sequence engine (SSM + I-spline + Oblique Trees + RLS + ACI).
- **Spoke 4 — [InvariaCore](https://chatchawich-c.github.io/InvariaCore)** (`v0.2.2`): Cyber-Physical Security, Finance/AML (`M*V=P*Y`), Audit (`H^1` Tripartite Sheaf), Nash Game Guard, and Spectral RMT.
- **Spoke 5 — [ICSO (`icso-core`)](https://chatchawich-c.github.io/icso-core)** (`v0.1.0`): 5-Stage Invariant Causal Sheaf-Operator (`#![no_std]`, Zero-Heap, Matrix-Free SEM–PCA–Sheaf, Woodbury-SEM, Sheaf-Monarch, Strassen, Python `PyO3`, R `extendr`, PLC Edge AI bridge).
