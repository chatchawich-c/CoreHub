# Born-PMM & Jensen Underestimation Imputation Contract

Dual License: `MIT OR Apache-2.0` | `SEED = 42`

## 1. Motivation & Claim Calibration
When computing nonlinear cumulative thermal or fatigue damage (e.g., Arrhenius cumulative thermal damage, CTD) from SCADA telemetry with missing intervals, deterministic imputation (`deterministic_linear`, `locf`, or point regression) suppresses local variance inside each gap, causing **Jensen underestimation** even when curvature corrections are applied afterward.

> **Claim Calibration:** Variance-preserving donor / Born-Hermite imputation reduces Jensen underestimation under simulated `MCAR`, `MAR`, and block-gap regimes. It does **not** guarantee unbiased recovery under arbitrary unmodeled `MNAR` dropout; all artifacts report conditional bounds per mechanism tag.

## 2. Declared Imputation Modes
Every thermal or fatigue benchmark consuming imputed SCADA series must declare `imputation_mode`:

- `deterministic_linear` — linear interpolation between observed endpoints (baseline).
- `locf` — last observation carried forward (baseline).
- `pmm_donor` — predictive mean matching (`k_donors` nearest observed points in predicted mean space).
- `born_hermite_sample` — donor matching paired with conditional sampling from normalized Born-Hermite density:

$$p_{\text{Born}}(y \mid \mathbf{z}_i) \propto \left|\sum_{k=0}^{M_h} c_k(\mathbf{z}_i)\, h_k\!\left(\frac{y - \hat{\mu}_i}{\hat{\sigma}_i}\right)\right|^2 + \varepsilon_{\text{nll}}, \quad \varepsilon_{\text{nll}} = 10^{-12}$$

- `gap_tilted_born_pmm` — stack-bounded (`MAX_CAND = 64`) exponential tilting `w_k = exp(gamma * y_k - eta_max)` (log-sum-exp stabilized) over candidate donor draws using `estimate_edge_tilt_gamma`, falling back to `gamma = 0` when `sigma1_sq <= 1e-12`.

Theoretical Hermite orthogonality / energy identities are tested separately at $\varepsilon = 0$.

## 3. Adaptive Routing Policy (Empirical Guidance)
Benchmark results across 4 datasets (`60` rows, `SEED = 42`, `artifacts/bench_imputation_jensen.md`) motivate routing rather than universal replacement:
- Route **stationary `MAR`** (`DB4_Penmanshiel`: `CTD_bias = +0.021%`, `DB5_LaHauteBorne`: `-0.080%`) and **`block_mnar` without edge-jump** (`synthetic_seed42`, `DB4_Penmanshiel`) to `born_hermite_sample`.
- Route **`block_mnar` with observed edge-jump drift** (`DB3_Kelmarsh`: `-3.824%` → `-0.535%`, `cov_Q95`: `0.9162` → `0.9905`; `DB5_LaHauteBorne`: `-2.938%` → `-1.544%`) to `gap_tilted_born_pmm`.

## 4. Verification Gates (Falsifiable Metrics)
| Metric | Definition | Gate |
| :--- | :--- | :--- |
| **Variance Ratio** | $R_{\text{var}} = \widehat{\sigma}_{T,\text{imp}}^2 / \sigma_{T,\text{ref}}^2$ | Closer to `1.0` than `deterministic_linear` on `MCAR`/`MAR` |
| **CTD Bias (%)** | $\frac{\widehat{\text{CTD}}_{\text{imp}} - \text{CTD}_{\text{ref}}}{\text{CTD}_{\text{ref}}} \times 100$ | Lower $|\text{Bias}_{\text{CTD}}|$ than `locf` / `deterministic_linear` under 1–6 h block gaps |
| **Coverage Q95** | Empirical fraction inside nominal 95% interval | Reported per mechanism tag (`Mcar`, `Mar`, `BlockMnar`) |
| **Empty Donor Pool** | Observed count below minimum `k_donors` | Must fail closed (`Err`), never emit `NaN` or silent fallback |

## 5. Rust `#![no_std]` Interface
Defined in `crates/core-nonparam/src/missing_mech.rs` (`13` unit tests + `5` theorem tests, `clippy -D warnings` = `0`):
- `ImputationMode`, `MissingMechanismTag`, `ImputationAuditReport`
- `impute_series_slice` (Zero-Heap slice-based implementation with fail-closed `Err(&'static str)`)
- `MAX_CAND` (`64`), `estimate_edge_tilt_gamma`, `gap_duration_tilted_born_pmm` (Zero-Heap, `libm` only).
