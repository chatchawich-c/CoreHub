// SPDX-License-Identifier: MIT OR Apache-2.0
//! Zero-heap MDL-penalized adaptive e-process (`MdlPenalizedEProcess`, `K <= 64`)
//! with adaptive decoherence shrinkage:
//! `gamma_t = min(1.0, (k_eff * ln(t + 1)) / (2 * t * c_t + eps_0))`
//! `p_tilde = (1 - gamma_t) * q + gamma_t * p_0`
//! `L_t^MDL = sum_{s=1}^t ln(p_tilde_{s, y_s} / p_{0, y_s}) - 0.5 * k_eff * ln(t + 1)`.

/// Error variants for `MdlPenalizedEProcess`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MdlEProcessError {
    InvalidDimension,
    InvalidConfig,
    NonFiniteInput,
    DomainViolation,
}

/// Stack-allocated MDL-penalized e-process (`K <= 64`).
#[derive(Clone, Copy, Debug)]
pub struct MdlPenalizedEProcess<const K: usize> {
    pub k_eff: f64,
    pub eps_0: f64,
    pub raw_log_wealth: f64,
    pub steps: u64,
}

impl<const K: usize> MdlPenalizedEProcess<K> {
    pub fn new(k_eff: f64, eps_0: f64) -> Result<Self, MdlEProcessError> {
        if K == 0 || K > 64 {
            return Err(MdlEProcessError::InvalidDimension);
        }
        if !k_eff.is_finite() || !eps_0.is_finite() || k_eff < 0.0 || eps_0 <= 0.0 {
            return Err(MdlEProcessError::InvalidConfig);
        }
        Ok(Self {
            k_eff,
            eps_0,
            raw_log_wealth: 0.0,
            steps: 0,
        })
    }

    /// Return MDL-penalized log-wealth `L_t^MDL`.
    #[inline]
    pub fn mdl_log_wealth(&self) -> f64 {
        let penalty = 0.5 * self.k_eff * libm::log((self.steps + 1) as f64);
        self.raw_log_wealth - penalty
    }

    /// Execute one adaptive shrinkage step observing outcome index `y_idx`
    /// without clamping `p_0` or `q`. Returns `(gamma_t, mdl_log_wealth)`.
    pub fn update(
        &mut self,
        q_dist: &[f64; K],
        p0_dist: &[f64; K],
        y_idx: usize,
        c_t: f64,
    ) -> Result<(f64, f64), MdlEProcessError> {
        if y_idx >= K {
            return Err(MdlEProcessError::InvalidDimension);
        }
        if !c_t.is_finite() || c_t < 0.0 {
            return Err(MdlEProcessError::DomainViolation);
        }
        let q_y = q_dist[y_idx];
        let p0_y = p0_dist[y_idx];
        if !q_y.is_finite()
            || !p0_y.is_finite()
            || q_y < 0.0
            || p0_y <= 0.0
            || p0_y > 1.0
            || q_y > 1.0
        {
            return Err(MdlEProcessError::DomainViolation);
        }

        let t_next = (self.steps + 1) as f64;
        let num = self.k_eff * libm::log(t_next + 1.0);
        let den = 2.0 * t_next * c_t + self.eps_0;
        let gamma_t = (num / den).clamp(0.0, 1.0);

        let p_tilde_y = (1.0 - gamma_t) * q_y + gamma_t * p0_y;
        let ratio = p_tilde_y / p0_y;
        if !ratio.is_finite() || ratio <= 0.0 {
            return Err(MdlEProcessError::NonFiniteInput);
        }
        self.raw_log_wealth += libm::log(ratio);
        self.steps += 1;
        Ok((gamma_t, self.mdl_log_wealth()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mdl_supermartingale_null_and_alternative() {
        let p0 = [0.25, 0.25, 0.25, 0.25];
        let q_alt = [0.70, 0.10, 0.10, 0.10];
        // Under null p0, E[p_tilde_y / p0_y] = sum_y p_tilde_y = 1
        let mut ep = MdlPenalizedEProcess::<4>::new(1.0, 1e-6).unwrap();
        let (gamma, _) = ep.update(&q_alt, &p0, 0, 0.5).unwrap();
        assert!((0.0..=1.0).contains(&gamma));

        // Exact one-step expectation check under p0
        let mut e_ratio = 0.0f64;
        for y in 0..4 {
            let mut local = MdlPenalizedEProcess::<4>::new(1.0, 1e-6).unwrap();
            local.update(&q_alt, &p0, y, 0.5).unwrap();
            e_ratio += p0[y] * libm::exp(local.raw_log_wealth);
        }
        assert!((e_ratio - 1.0).abs() <= 1e-12, "e_ratio={e_ratio}");

        // Fail-closed on zero p0
        assert!(ep.update(&q_alt, &[0.0, 0.5, 0.25, 0.25], 0, 0.5).is_err());
    }
}
