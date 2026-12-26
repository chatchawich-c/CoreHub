// SPDX-License-Identifier: MIT OR Apache-2.0
//! Zero-heap conformal power e-process (`ConformalPowerEProcess`, `CAL_SIZE <= 256`).
//!
//! Computes empirical conformal p-value `u_t = (1 + #{s_i >= s_t}) / (m + 1) in (0, 1]`
//! against a circular baseline calibration buffer and updates the power calibrator
//! `e_t = kappa_e * u_t^{kappa_e - 1}` (`kappa_e in (0, 1)`).

/// Error variants for `ConformalPowerEProcess`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConformalEProcessError {
    InvalidDimension,
    InvalidConfig,
    NonFiniteInput,
}

/// Stack-allocated conformal power e-process (`CAL_SIZE <= 256`).
#[derive(Clone, Debug)]
pub struct ConformalPowerEProcess<const CAL_SIZE: usize> {
    buffer: [f64; CAL_SIZE],
    head: usize,
    filled: usize,
    pub kappa_e: f64,
    pub log_wealth: f64,
    pub steps: u64,
}

impl<const CAL_SIZE: usize> ConformalPowerEProcess<CAL_SIZE> {
    pub fn new(kappa_e: f64) -> Result<Self, ConformalEProcessError> {
        if CAL_SIZE == 0 || CAL_SIZE > 256 {
            return Err(ConformalEProcessError::InvalidDimension);
        }
        if !kappa_e.is_finite() || kappa_e <= 0.0 || kappa_e >= 1.0 {
            return Err(ConformalEProcessError::InvalidConfig);
        }
        Ok(Self {
            buffer: [0.0; CAL_SIZE],
            head: 0,
            filled: 0,
            kappa_e,
            log_wealth: 0.0,
            steps: 0,
        })
    }

    /// Push a baseline calibration score into the circular buffer without updating wealth.
    pub fn push_baseline(&mut self, score: f64) -> Result<(), ConformalEProcessError> {
        if !score.is_finite() {
            return Err(ConformalEProcessError::NonFiniteInput);
        }
        self.buffer[self.head] = score;
        self.head = (self.head + 1) % CAL_SIZE;
        if self.filled < CAL_SIZE {
            self.filled += 1;
        }
        Ok(())
    }

    /// Compute empirical conformal p-value `u_t in (0, 1]` for `score`.
    pub fn conformal_pvalue(&self, score: f64) -> Result<f64, ConformalEProcessError> {
        if !score.is_finite() {
            return Err(ConformalEProcessError::NonFiniteInput);
        }
        let mut ge_count = 0usize;
        for &s in self.buffer.iter().take(self.filled) {
            if s >= score {
                ge_count += 1;
            }
        }
        Ok(((1 + ge_count) as f64) / ((self.filled + 1) as f64))
    }

    /// Score `score` against current calibration buffer, update wealth using
    /// `e_t = kappa_e * u_t^{kappa_e - 1}`, and return `(u_t, e_t, log_wealth)`.
    /// Does not push `score` into the baseline buffer (call `push_baseline` when certified clean).
    pub fn update(&mut self, score: f64) -> Result<(f64, f64, f64), ConformalEProcessError> {
        let u_t = self.conformal_pvalue(score)?;
        let e_t = self.kappa_e * libm::pow(u_t, self.kappa_e - 1.0);
        if !e_t.is_finite() || e_t <= 0.0 {
            return Err(ConformalEProcessError::NonFiniteInput);
        }
        self.log_wealth += libm::log(e_t);
        self.steps += 1;
        Ok((u_t, e_t, self.log_wealth))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_conformal_pvalue_and_power_calibrator_expectation() {
        let mut ep = ConformalPowerEProcess::<100>::new(0.5).unwrap();
        for i in 1..=100 {
            ep.push_baseline(i as f64).unwrap();
        }
        // Score larger than all 100 baseline scores -> u_t = 1 / 101
        let (u_ext, e_ext, _) = ep.update(101.0).unwrap();
        assert!((u_ext - (1.0 / 101.0)).abs() <= 1e-12);
        assert!(e_ext > 4.0);

        // Under uniform u in (0, 1], E[kappa * u^{kappa - 1}] = 1; discrete Riemann sum <= 1 + O(1/m)
        let mut sum_e = 0.0f64;
        for k in 1..=101 {
            let u = (k as f64) / 101.0;
            sum_e += 0.5 * libm::pow(u, -0.5);
        }
        let mean_e = sum_e / 101.0;
        assert!(mean_e > 0.90 && mean_e <= 1.05, "mean_e={mean_e}");
        assert!(ep.update(f64::NAN).is_err());
    }
}
