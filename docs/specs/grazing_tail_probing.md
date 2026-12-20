# Near-Miss Angular Tail Probing Specification

Dual License: `MIT OR Apache-2.0` | `SEED = 42`

## 1. Bounded Estimator Definition (Zero Math-Washing)
Rather than borrowing physical scattering cross-sections without dimensional justification, near-miss / grazing anomaly detection uses the bounded angular deflection between consecutive normalized state vectors:

$$\theta_t = \arccos\!\left(\operatorname{clip}\!\left(\frac{\mathbf{x}_t \cdot \mathbf{x}_{t-1}}{\|\mathbf{x}_t\|_2 \, \|\mathbf{x}_{t-1}\|_2},\, -1,\, 1\right)\right), \quad \|\mathbf{x}_t\|_2 > \varepsilon_{\text{norm}}$$

Paired with a rolling Hill / Extreme Value Theory (EVT) tail-index monitor, $\theta_t$ serves strictly as an **early-warning feature** alongside baseline hard-threshold and wavelet detectors.

## 2. Mandatory Negative Control
Every benchmark reporting precision/recall or lead-time on fault-onset windows must include a **negative control**:
- Synthetic stationary `AR(1)` process driven by heavy-tailed Student-$t$ noise (`df = 3`, `SEED = 42`) with **zero injected faults**.
- Verify that the detector does not trigger unbounded false alarms solely from increased tail heaviness under stationarity.
