// SPDX-License-Identifier: MIT OR Apache-2.0
//! Zero-heap 1D Kalman adaptive fusion e-process (`KalmanAdaptiveFusion`, `J <= 32`).
//!
//! Uses strictly predictable prior estimates `theta_hat_{j, t|t-1}` **before**
//! observing round `t` outcomes, mapped via log-sum-exp stabilized softmax to
//! simplex weights `w_{j, t}` so `sum_j w_{j, t} * e_{j, t}` preserves the
//! supermartingale property.

/// Error variants for `KalmanAdaptiveFusion`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KalmanFusionError {
    InvalidDimension,
    InvalidConfig,
    NonFiniteInput,
    DomainViolation,
}

/// Stack-allocated Kalman adaptive e-value fuser (`J <= 32`).
#[derive(Clone, Debug)]
pub struct KalmanAdaptiveFusion<const J: usize> {
    pub theta_pred: [f64; J],
    pub var_pred: [f64; J],
    pub rho_forget: f64,
    pub q_proc: f64,
    pub r_meas: f64,
    pub temp: f64,
    pub log_wealth: f64,
    pub steps: u64,
}

impl<const J: usize> KalmanAdaptiveFusion<J> {
    pub fn new(
        rho_forget: f64,
        q_proc: f64,
        r_meas: f64,
        temp: f64,
    ) -> Result<Self, KalmanFusionError> {
        if J == 0 || J > 32 {
            return Err(KalmanFusionError::InvalidDimension);
        }
        if !rho_forget.is_finite()
            || !q_proc.is_finite()
            || !r_meas.is_finite()
            || !temp.is_finite()
            || rho_forget <= 0.0
            || rho_forget > 1.0
            || q_proc < 0.0
            || r_meas <= 0.0
            || temp <= 0.0
        {
            return Err(KalmanFusionError::InvalidConfig);
        }
        Ok(Self {
            theta_pred: [0.0; J],
            var_pred: [1.0; J],
            rho_forget,
            q_proc,
            r_meas,
            temp,
            log_wealth: 0.0,
            steps: 0,
        })
    }

    /// Compute strictly predictable simplex weights `w_{j, t}` from `theta_pred`.
    pub fn prior_weights(&self, out: &mut [f64; J]) -> Result<(), KalmanFusionError> {
        let mut max_v = f64::NEG_INFINITY;
        for &th in &self.theta_pred {
            if !th.is_finite() {
                return Err(KalmanFusionError::NonFiniteInput);
            }
            if th > max_v {
                max_v = th;
            }
        }
        let inv_temp = 1.0 / self.temp;
        let mut sum = 0.0f64;
        for (j, w_j) in out.iter_mut().enumerate() {
            let v = libm::exp((self.theta_pred[j] - max_v) * inv_temp);
            *w_j = v;
            sum += v;
        }
        if !sum.is_finite() || sum <= 0.0 {
            return Err(KalmanFusionError::NonFiniteInput);
        }
        let inv_s = 1.0 / sum;
        for w_j in out.iter_mut() {
            *w_j *= inv_s;
        }
        Ok(())
    }

    /// Fuse round-`t` e-values using prior weights, update wealth, and then update
    /// the 1D Kalman filters for round `t+1`. Returns `(fused_e, log_wealth)`.
    pub fn update(&mut self, e_values: &[f64; J]) -> Result<(f64, f64), KalmanFusionError> {
        let mut weights = [0.0f64; J];
        self.prior_weights(&mut weights)?;

        let mut fused_e = 0.0f64;
        for (j, &e_j) in e_values.iter().enumerate() {
            if !e_j.is_finite() || e_j <= 0.0 {
                return Err(KalmanFusionError::DomainViolation);
            }
            fused_e += weights[j] * e_j;
        }
        if !fused_e.is_finite() || fused_e <= 0.0 {
            return Err(KalmanFusionError::DomainViolation);
        }
        self.log_wealth += libm::log(fused_e);
        self.steps += 1;

        // Post-observation Kalman update + forgetting prediction for next step
        let inv_rho = 1.0 / self.rho_forget;
        for (j, &e_j) in e_values.iter().enumerate() {
            let y_j = libm::log(e_j);
            let k_gain = self.var_pred[j] / (self.var_pred[j] + self.r_meas);
            let theta_post = self.theta_pred[j] + k_gain * (y_j - self.theta_pred[j]);
            let var_post = (1.0 - k_gain) * self.var_pred[j];
            self.theta_pred[j] = theta_post;
            self.var_pred[j] = var_post * inv_rho + self.q_proc;
        }
        Ok((fused_e, self.log_wealth))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_kalman_fusion_supermartingale_and_adaptation() {
        let mut kf = KalmanAdaptiveFusion::<3>::new(0.95, 0.01, 0.25, 1.0).unwrap();
        let mut w = [0.0; 3];
        kf.prior_weights(&mut w).unwrap();
        assert!((w[0] - (1.0 / 3.0)).abs() <= 1e-12);

        // Source 1 consistently delivers strong e-values while others stay neutral
        for _ in 0..8 {
            kf.update(&[0.9, 2.5, 0.9]).unwrap();
        }
        kf.prior_weights(&mut w).unwrap();
        assert!((w.iter().sum::<f64>() - 1.0).abs() <= 1e-12);
        assert!(w[1] > w[0] && w[1] > w[2]);
        assert!(kf.log_wealth > 0.0);

        // Fail-closed on zero/negative e-value
        assert!(kf.update(&[1.0, 0.0, 1.0]).is_err());
    }
}
