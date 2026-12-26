// SPDX-License-Identifier: MIT OR Apache-2.0
//! Zero-heap quantized energy-burst Poisson e-process (`QuantizedBurstEProcess`).
//!
//! Accumulates log-wealth for count observations `N_s >= 0` under variable
//! background intensity `lambda_0 > 0`:
//! `Delta ln M_s = theta_s * N_s - lambda_0 * (exp(theta_s) - 1)` with `theta_s in [0, theta_max]`.

/// Error variants for `QuantizedBurstEProcess`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BurstEProcessError {
    InvalidConfig,
    NonFiniteInput,
    DomainViolation,
}

/// Unclamped Poisson supermartingale log-wealth accumulator for quantized bursts.
#[derive(Clone, Copy, Debug)]
pub struct QuantizedBurstEProcess {
    pub theta_max: f64,
    pub log_wealth: f64,
    pub steps: u64,
}

impl QuantizedBurstEProcess {
    pub fn new(theta_max: f64) -> Result<Self, BurstEProcessError> {
        if !theta_max.is_finite() || theta_max <= 0.0 {
            return Err(BurstEProcessError::InvalidConfig);
        }
        Ok(Self {
            theta_max,
            log_wealth: 0.0,
            steps: 0,
        })
    }

    /// Return current wealth `M_t = exp(log_wealth)`.
    #[inline]
    pub fn wealth(&self) -> f64 {
        libm::exp(self.log_wealth)
    }

    /// Update log-wealth with burst count `n_s`, baseline rate `lambda_0 > 0`, and tilt `theta_s`.
    pub fn update(
        &mut self,
        n_s: u64,
        lambda_0: f64,
        theta_s: f64,
    ) -> Result<f64, BurstEProcessError> {
        if !lambda_0.is_finite() || !theta_s.is_finite() {
            return Err(BurstEProcessError::NonFiniteInput);
        }
        if lambda_0 <= 0.0 || theta_s < 0.0 || theta_s > self.theta_max {
            return Err(BurstEProcessError::DomainViolation);
        }
        let delta = theta_s * (n_s as f64) - lambda_0 * libm::expm1(theta_s);
        if !delta.is_finite() {
            return Err(BurstEProcessError::NonFiniteInput);
        }
        self.log_wealth += delta;
        self.steps += 1;
        Ok(self.log_wealth)
    }

    /// Ville rejection test at level `alpha in (0, 1)`.
    #[inline]
    pub fn is_rejected(&self, alpha: f64) -> bool {
        if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
            return false;
        }
        self.log_wealth >= -libm::log(alpha)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_quantized_burst_exact_martingale_and_rejection() {
        // Exact analytical E[exp(theta * N - lambda_0 * (exp(theta) - 1))] = 1 for Poisson(lambda_0)
        let lambda_0 = 2.0f64;
        let theta = 0.6f64;
        let mut e_m = 0.0f64;
        let mut fact = 1.0f64;
        for k in 0..30u64 {
            if k > 0 {
                fact *= k as f64;
            }
            let p_k = libm::exp(-lambda_0) * libm::pow(lambda_0, k as f64) / fact;
            let mut ep = QuantizedBurstEProcess::new(2.0).unwrap();
            ep.update(k, lambda_0, theta).unwrap();
            e_m += p_k * ep.wealth();
        }
        assert!((e_m - 1.0).abs() <= 1e-12, "E[M]={e_m}");

        // Under sustained burst excess (n_s = 12 >> lambda_0 = 2), wealth crosses 1/0.05 = 20
        let mut ep = QuantizedBurstEProcess::new(2.0).unwrap();
        for _ in 0..5 {
            ep.update(12, 2.0, 0.8).unwrap();
        }
        assert!(ep.is_rejected(0.05));
        assert!(ep.update(1, 0.0, 0.5).is_err());
        assert!(ep.update(1, 2.0, 3.0).is_err());
    }
}
