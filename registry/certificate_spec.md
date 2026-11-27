# `*Core Standard v1.0` — Unified `CertificateEmitter` Specification

Every Pure-Rust Core crate in the `*Core` ecosystem implements the `CertificateEmitter` trait in `src/cert.rs` (zero external dependencies, `#![no_std]` compatible or `#[cfg(feature = "std")]` gated) and exposes `emit_smt2()` and `emit_lean4()` at the Python package top-level (`__all__`):

```rust
pub trait CertificateEmitter {
    fn emit_smt2(&self) -> String;
    fn emit_lean4(&self) -> String;
}
```

## Spoke Certificate Contracts

| Spoke | Rust Module | Python Top-Level | Formal Properties Certified |
| :--- | :--- | :--- | :--- |
| **AnemoCore** (`v0.3.5`) | `crates/anemocore/src/cert.rs` | `anemocore.emit_smt2/emit_lean4` | Betz bound ($0 \le C_p \le 16/27$) & KAM-VSG detuned stability ($\omega_{\mathrm{ctrl}} \ne \omega_n$, $\gamma > 0$) |
| **AetioCore** (`v0.1.6`) | `semflow/crates/sem-traits/src/cert.rs` | `aetiocore_sem.emit_smt2/emit_lean4`, `aetiocore_sem_dl.emit_smt2/emit_lean4` | Structural DAG acyclicity & positive-definite model-implied covariance ($\Sigma(\theta) \succ 0$) |
| **StromaCore** (`v0.1.2`) | `crates/stroma-core/src/cert.rs` | `stromacore.emit_smt2/emit_lean4` | Monotonic I-spline slope non-negativity ($\text{slope} \ge 0$) & Lipschitz continuity ($L \ge 0$) |
| **InvariaCore** (`v0.2.2`) | `crates/invariacore-core/src/cert.rs` | `invariacore.emit_smt2/emit_lean4`, `invariacore_dl.emit_smt2/emit_lean4` | Null-space collapse resistance ($\sigma_{\min} > 0$), account conservation ($\Delta B \approx 0$), Nash payoff $\le 0$ |

## Verification Protocol
`verifiers/run_z3_verify.py` invokes `emit_smt2()` and `emit_lean4()` across all 6 Python packages, archives the generated scripts under `verifiers/certificates/`, and checks negated safety-property satisfiability (`unsat` = theorem proved) via `z3-solver`.
