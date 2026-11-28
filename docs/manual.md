# *Core Ecosystem API & User Manual

> **Covers:** `CoreHub` (`v0.1.2`) · `AnemoCore` (`v0.3.5`) · `AetioCore` (`v0.1.6`) · `StromaCore` (`v0.1.2`) · `InvariaCore` (`v0.2.2`)  
> **Architecture:** Pure-Rust Core + Python (`PyO3`) + R (`extendr`) + Formal Verification (`Z3 SMT-LIB2` / `Lean 4`)  
> **Funding:** EU Erasmus+ CBHE **ECO-WIND** (Grant No. `ERASMUS-EDU-2025-CBHE-101177220`)

---

## 1. Installation

```bash
pip install anemocore aetiocore-sem aetiocore-sem-dl stromacore invariacore invariacore-dl
```

All four core libraries execute pure-Rust kernels with standalone memory footprints of **`28.86 – 30.13 MiB`** (~5x below the `150.0 MiB` edge budget).

---

## 2. `AnemoCore` (`v0.3.5`) — Wind Energy, Turbine Physics & SCADA

**Import:** `import anemocore`

### 2.1 High-Level Facade Classes
| Class | Purpose | Inputs | Outputs |
| :--- | :--- | :--- | :--- |
| `WindClimate` | Wind climate, Weibull MLE, vertical shear, QMC $\mathbb{E}[V^3]$ | `data: list[float] \| np.ndarray` (wind speed `m/s`) | Object with `.fit_weibull()`, `.cubic_expectation(n)` |
| `WindFarm` | Wake superposition, bankable AEP, KAM-VSG simulation | Turbine `(x, y)`, wind series, farm spec | AEP (`GWh/yr`), wake deficit, net power |
| `Drivetrain` | Gearbox thermal-tribology, EHL film, ISO 281 $L_{10m}$ | Temperatures (`K`/`°C`), load, `rpm`, `dt_sec` | `.run(...)` returning Thermal Stress $P_1\text{--}P_6$, $L_{10m}$ |
| `AeroRotor` | Rotor aerodynamics and power curve | `AeroRotor()` (no constructor args) | Power / torque / thrust across wind speeds |
| `FleetSCADA` | Farm-wide SCADA diagnostics | Multi-turbine SCADA matrix | Missingness & cross-turbine residual report |

### 2.2 Core Functions (`anemocore.*` in Python / `anemocorer` in R)
| Function | Inputs | Returns | Description |
| :--- | :--- | :--- | :--- |
| `fit_weibull(data)` | `data`: 1D wind speed array (`m/s`) | `(k, c)` / Weibull fit | 2-parameter Weibull MLE (`shape k`, `scale c`) |
| `qmc_weibull_cubic(k, c, n)` | `k: float`, `c: float`, `n: int` | `float` ($\mathbb{E}[V^3]$) | Quasi-Monte Carlo cubic wind speed expectation |
| `kam_vsg_step(...)` | `rocof`, `delta_f`, `t_aero_disturb_nm`, `dt` | Step output (`p_wt_mw`, `t_em_nm`, `t_junction_c`, ...) | 1-step KAM Golden-Ratio Virtual Synchronous Generator |
| `wpt_db4_indicators(v)` | `v`: `list[float]` (`len >= 8`, divisible by 8) | `(p_low_mid, p_high, kappa_high, h3_renyi, band_energies)` | 3-level Daubechies-4 Wavelet Packet Transform |
| `quasicrystal_shift_add_energies(sig)` | `sig`: `list[int]` (ADC ints, divisible by 8) | `list[int]` (8 band energies) | Zero-FPU shift-add filter for Cortex-M4 |
| `fib_qmc_limit_state(u)` | `u`: 6D vector in $[0, 1)^6$ | `(r_cap, s_load, g_val, dtf)` | O(1)-RAM 6D Fibonacci-Korobov limit-state eval |
| `fib_golden_stopping(dtf, a0, b0, tol, max_iter)` | `dtf ∈ [0,1]`, `[a0, b0]`, `tol`, `max_iter` | `(s_star, final_width, iterations)` | Golden-section optimal stopping threshold |
| `market_roll_spread(bids, ask)` | `bids: list[float]`, `ask: float` | `list[float]` | Roll's effective bid-ask spread |
| `phyllotaxis_aerothermal_snapshot(...)` | `(x, y)`, wind speed/dir, `t_amb_k`, `yaw_deg` | Wake + gearbox oil temp (`K`) | 3D Bastankhah wake + exponential thermal ODE |
| `emit_smt2(...)` / `emit_lean4(...)` | Stability bound parameters | `str` (SMT-LIB2 / Lean 4) | Formal verification proof artifacts |

```python
import numpy as np
import anemocore

wind = np.random.default_rng(42).weibull(2.1, size=1000) * 8.5
fit = anemocore.fit_weibull(wind.tolist())
e_v3 = anemocore.qmc_weibull_cubic(2.1, 8.5, 4181)
print("Weibull:", fit, "E[V^3]:", e_v3)
```

---

## 3. `AetioCore` (`v0.1.6`) — Structural Equation Modeling & Causal Inference

### 3.1 `aetiocore_sem` (PLS-SEM, PLSc-SEM, CB-SEM)
| Function / Class | Inputs | Returns | Description |
| :--- | :--- | :--- | :--- |
| `parse_spec(dsl_str)` | `dsl_str`: `lavaan`-style DSL (`=~`, `~`, `~~`) | `dict` (`formula`, `measurements`, `regressions`, `covariances`) | Validates and parses DSL via Rust `sem-dsl` |
| `SEM(formula, method="pls", estimator="ml", n_boot=0, max_iter=500, tol=1e-6)` | `method`: `"pls"`, `"plsc"`, or `"cb"` | `SEM` instance | `.fit(df)` accepts Pandas/Polars DataFrame; `.summary()` returns `str` |
| `fit_sem(spec, data, method="cb", ...)` | `spec`: `str \| dict`, `data`: DataFrame | Fitted `SEM` | One-call fit shortcut |
| `fit_indices(fit_result)` | Fitted `SEM` or raw result | `dict` (`chi2`, `cfi`, `tli`, `rmsea`, `srmr` or `rho_A`, `ave`, `cr`, `r2`) | Extracts model fit and construct reliability indices |
| `propagate_risk(fit_result, shocks)` | Fitted model, `shocks: dict[str, float]` | `dict[str, float]` ($\Delta\eta = (I-B)^{-1}\Gamma\Delta\xi$) | Total causal shock propagation across the DAG |
| `fit_cb_f32(model_str, data, col_names, max_iter=500)` | `model_str`, `float32` ndarray, `col_names` | `PyCbResult` | Low-level fast CB-SEM solver |

### 3.2 `aetiocore_sem_dl` (`EdgeWhiteBoxSEM` + `do`-Intervention)
| Function / Class | Inputs | Returns | Description |
| :--- | :--- | :--- | :--- |
| `EdgeWhiteBoxSEM(formula, knots=6, smooth_lambda=1e-4, max_iter=300)` | `formula` (e.g. `"LY =~ y\nLX =~ x0 + x1\nLY ~ LX"`) | `EdgeWhiteBoxSEM` | Non-linear spline white-box SEM |
| `.fit(df_train, df_cal=None, conformal_alpha=0.05)` | `df_train`, optional `df_cal` | `self` | Fits edge splines and calibrates conformal intervals |
| `.edge_curve(from_var, to_var, n_points=100)` | Source/target variable names | `dict` (`edge_type`, `x`, `y_centered`, `local_elasticity`) | Inspects learned edge response & elasticity |
| `.predict(df, target)` | `df`, `target: str` | `dict` (`y_true`, `y_pred`, `conformal_half_width`) | Predicts target with conformal half-width |
| `.intervene(df, do_var, delta, target)` / `intervene_do(...)` | `do_var`, `delta` (SD units), `target` | `dict` (`total_effect`, `direct_effect`, `indirect_effect`, `conformal_half_width`) | Counterfactual `do(var += delta)` decomposition |

```python
import pandas as pd
import aetiocore_sem as asem

df = pd.DataFrame({"x1": [1.0, 2.0, 3.0, 4.0], "x2": [1.1, 1.9, 3.1, 3.9], "y1": [2.0, 4.1, 5.9, 8.1]})
m = asem.fit_sem("LX =~ x1 + x2\nLY =~ y1\nLY ~ LX", df, method="plsc")
print(m.summary())
print("Risk propagation:", asem.propagate_risk(m, {"LX": 1.0}))
```

---

## 4. `StromaCore` (`v0.1.2`) — 4-Stratum Tabular, Sequence, OOD & Conformal

**Import:** `import stromacore` (scikit-learn compatible)

### 4.1 Estimators
| Class / Function | Key Parameters | Methods & Outputs | Description |
| :--- | :--- | :--- | :--- |
| `StromaRegressor(...)` | `depth=4`, `n_estimators=60`, `max_oblique_nnz=3`, `global_basis=True`, `monotone_constraints=None`, `online_rls=True`, `rho=0.995`, `lr=0.1`, `lambda_=1.0`, `gate_lambda=0.0` | `.fit(X, y)`, `.predict(X) -> np.ndarray`, `.predict_decomposed(X) -> (g, t, r)`, `.ood_score(X)`, `.partial_fit_online(x_t, y_t)`, `.score(X, y) -> R²` | 4-stratum regressor (Global Ridge + Oblique Trees + Online RLS + OOD Gate) |
| `StromaDistributional(...)` | `dist="gaussian"`, `alpha=0.1`, `aci_gamma=0.01`, `nu=4.0` + `StromaRegressor` kwargs | `.predict_dist(X) -> (mean, std)`, `.predict_interval(X) -> (lower, upper)` | Probabilistic & Adaptive Conformal intervals |
| `StromaClassifier(...)` | `StromaRegressor` kwargs (`loss="logloss"`) | `.predict_proba(X) -> (n, 2)`, `.predict_classes(X) -> int64`, `.score(X, y) -> acc` | Binary classifier |
| `StromaForecaster(...)` | `use_dilated_kernels=True` + `StromaRegressor` kwargs | `.fit_series(series, y)`, `.predict_series(series)`, `.score_series(series, y)` | Time-series forecaster with SSM + Dilated PPV features |
| `fit_stroma(X, y, **kwargs)` | `X: 2D array`, `y: 1D array` | `StromaModelCore` | Direct Rust core entry point |

### 4.2 Feature & Metric Utilities
- `ssm_transform(series)` — State-space structural transform (`float32` input)
- `dilated_ppv_features(series)` — Dilated convolutional PPV features (`float32` input)
- `crps_gaussian(mu, sigma, y)` — Continuous Ranked Probability Score for Gaussian forecasts
- `online_aci_calibrate(...)` — Online Adaptive Conformal Inference calibration
- `rmse(y_true, y_pred)` & `empirical_coverage(y_true, lo, hi)`

```python
import numpy as np
from stromacore import StromaDistributional, empirical_coverage

rng = np.random.default_rng(42)
X = rng.normal(size=(500, 8))
y = X[:, 0] * 2.0 + 0.5 * X[:, 1] + rng.normal(scale=0.2, size=500)
model = StromaDistributional(alpha=0.1).fit(X[:400], y[:400])
lo, hi = model.predict_interval(X[400:])
print("Coverage:", empirical_coverage(y[400:], lo, hi))
```

---

## 5. `InvariaCore` (`v0.2.2`) — Cyber-Physical, Financial & Audit Invariants

### 5.1 `WhiteBoxCyberSEM` (Zero-Attack Training)
Trains exclusively on **healthy/normal data (`X_healthy`)**:
- **Constructor:** `WhiteBoxCyberSEM(edges, a_matrix, sample_rate_hz=1000.0, target_hz=2.518, goertzel_window=667, alpha=0.01, gamma=0.005, spectral_tau=12.0)`
- **Methods:**
  - `.fit(X_healthy, hf_healthy=None) -> self`
  - `.predict_score(X, hf_signal=None) -> np.ndarray`
  - `.predict(X, hf_signal=None) -> np.ndarray` (`0` = normal, `1` = `CYBER_ATTACK` or `PHYSICAL_FAULT`)
  - `.diagnose(X, hf_signal=None) -> list[DiagnosisReport]` returning `category` (`"HEALTHY"`, `"WEATHER_DRIFT"`, `"PHYSICAL_FAULT"`, `"CYBER_ATTACK"`), `score`, `threshold`, `confidence`, `layer_residuals`, and `compromised_nodes`.

### 5.2 Domain Namespaces (`invariacore.physics`, `.finance`, `.audit`, `.RedTeamInjector`)
| Function | Inputs | Returns | Description |
| :--- | :--- | :--- | :--- |
| `check_seven_si(a_matrix, m_inv, n_sensors, samples, sensor_thr)` | Flattened `A`, dims, samples, threshold | `list[(si_norm, max_drift, bad_sensors)]` | 7-SI physical invariant checks |
| `sheaf_energy(n_nodes, edges, x, node_thr)` | Node count, edges, state `x`, threshold | `(dirichlet_energy, common_mode_shift, bad_nodes)` | Sheaf Dirichlet energy separating common-mode drift from faults |
| `cpg_step(samples, fleet_rocof, fs_hz, target_hz, window)` | HF signal, `fs_hz`, `target_hz`, `window` | `list[(ratio, ..., is_alert)]` | Goertzel spectral resonance detector |
| `aci_update(target_alpha, gamma, cal_scores, score)` | `alpha`, `gamma`, cal scores, new score | `(is_alert, threshold, confidence)` | Online Adaptive Conformal threshold update |
| `arrhenius_ctd(temps_k, dt_sec, ea, t_ref)` | Temps (`K`), `dt_sec`, `ea`, `t_ref` | `(cumulative_vec, total_ctd)` | Arrhenius Cumulative Thermal Dose |
| `betz_residual(v, rho, area, p_pred)` | Wind speed, density, rotor area, predicted power | `(residual_norm, betz_limit_ratio)` | Betz aerodynamic limit residual |
| `yaw_invariant(wind_deg, nacelle_deg, p)` | Wind & nacelle angles (`deg`), power | `(cos_err, sin_err, ...)` | Yaw alignment invariant |
| `mule_guard_step(inflow, outflow, fee, kyc_income, pt_lim, vel_lim)` | Flows, fee, KYC income, limits | `(net_flow, ratio, ..., is_alert)` | Mule / money-laundering guard (`finance`) |
| `macro_cash_witness(cash_ratio, vat_ratio, elec_ratio, pos_ratio)` | Cash, VAT, electricity, POS ratios | `float` | Macro cash-economy anomaly witness (`finance`) |
| `id_recycling_step(id_events, physical_capacity, padding_limit)` | ID events, physical capacity, limit | `(excess, ratio, is_alert)` | Stealth ID recycling detector (`audit`) |
| `unique_id_entropy(id_counts)` | `list[int]` counts per ID | `float` (Shannon entropy) | ID diversity entropy (`audit`) |
| `solve_minimax_nash(payoff_matrix, iters, eta)` | 2D payoff matrix, iterations, `eta` | `(equilibrium_weights, game_value)` | Minimax Nash equilibrium solver |
| `RedTeamInjector.inject_fdia_step / inject_apt_drift / inject_resonance` | Time series, `start_idx`, attack params | `list[float]` | Synthetic FDIA / APT drift / resonance injection |

### 5.3 `invariacore_dl` (Deep Learning Invariant Guards)
- `SheafGuard(edges)` — `.fit(samples, epochs, lr, adversarial_game)`, `.energy(x)`, `.predict_score(samples)`, `.predict(samples) -> list[bool]`, `.attribute(x) -> list[float]`, `.threshold()`
- `DimInvariantNet(n_features, n_invariants)` — `.fit(...)`, `.residual(x) -> float`, `.threshold() -> float`
- `SpectralObserverNet(omega, zeta)` — `.fit(sequences, ...)`, `.innovation_energy(seq) -> float`, `.threshold() -> float`
