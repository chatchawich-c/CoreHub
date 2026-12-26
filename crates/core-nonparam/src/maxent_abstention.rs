// SPDX-License-Identifier: MIT OR Apache-2.0
//! Two-layer MaxEnt abstention gate and unclamped fixed-odds supermartingale
//! wealth accumulator (`#![no_std]`, zero-heap, fail-closed).

/// Error variants for `MaxEntAbstentionGate` and `FixedOddsSupermartingale`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AbstentionError {
    InvalidConfig,
    NonFiniteInput,
    DomainViolation,
}

/// Decision emitted by [`MaxEntAbstentionGate::evaluate`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AbstentionDecision {
    pub act: bool,
    pub kl_margin: f64,
    pub ev_margin: f64,
}

/// Two-layer abstention gate:
/// `A_t = 1{kl_hat - eps_kl > tau_abs} * 1{f_t * (b * p_tilde - 1) > kappa_ev}`.
#[derive(Clone, Copy, Debug)]
pub struct MaxEntAbstentionGate {
    pub tau_abs: f64,
    pub kappa_ev: f64,
    pub f_max: f64,
}

impl MaxEntAbstentionGate {
    /// Construct a validated gate with `0 < f_max < 1`.
    pub fn new(tau_abs: f64, kappa_ev: f64, f_max: f64) -> Result<Self, AbstentionError> {
        if !tau_abs.is_finite()
            || !kappa_ev.is_finite()
            || !f_max.is_finite()
            || tau_abs < 0.0
            || f_max <= 0.0
            || f_max >= 1.0
        {
            return Err(AbstentionError::InvalidConfig);
        }
        Ok(Self {
            tau_abs,
            kappa_ev,
            f_max,
        })
    }

    /// Evaluate the two-layer abstention gate without clamping probabilities.
    pub fn evaluate(
        &self,
        kl_hat: f64,
        eps_kl: f64,
        payoff_b: f64,
        p_tilde: f64,
        fraction_f: f64,
    ) -> Result<AbstentionDecision, AbstentionError> {
        if !kl_hat.is_finite()
            || !eps_kl.is_finite()
            || !payoff_b.is_finite()
            || !p_tilde.is_finite()
            || !fraction_f.is_finite()
        {
            return Err(AbstentionError::NonFiniteInput);
        }
        if eps_kl < 0.0 || payoff_b <= 1.0 || p_tilde < 0.0 || p_tilde > 1.0 {
            return Err(AbstentionError::DomainViolation);
        }
        if fraction_f < 0.0 || fraction_f > self.f_max {
            return Err(AbstentionError::DomainViolation);
        }

        let kl_margin = kl_hat - eps_kl;
        let ev_margin = fraction_f * (payoff_b * p_tilde - 1.0);
        let act = kl_margin > self.tau_abs && ev_margin > self.kappa_ev;
        Ok(AbstentionDecision {
            act,
            kl_margin,
            ev_margin,
        })
    }
}

/// Unclamped fixed-odds supermartingale wealth process:
/// `W_t = W_{t-1} * (1 + A_t * f_t * R_t)` with `f_t in [0, f_max]`, `f_max < 1`.
///
/// Guarantees `1 + f_t * R_t > 0` for all `R_t >= -1` without probability clamping.
#[derive(Clone, Copy, Debug)]
pub struct FixedOddsSupermartingale {
    pub f_max: f64,
    pub log_wealth: f64,
    pub steps: u64,
    pub active_steps: u64,
}

impl FixedOddsSupermartingale {
    pub fn new(f_max: f64) -> Result<Self, AbstentionError> {
        if !f_max.is_finite() || f_max <= 0.0 || f_max >= 1.0 {
            return Err(AbstentionError::InvalidConfig);
        }
        Ok(Self {
            f_max,
            log_wealth: 0.0,
            steps: 0,
            active_steps: 0,
        })
    }

    /// Return current wealth `W_t = exp(log_wealth)`.
    #[inline]
    pub fn wealth(&self) -> f64 {
        libm::exp(self.log_wealth)
    }

    /// Update wealth with realized unit return `r_t >= -1.0`.
    pub fn update(&mut self, act: bool, fraction_f: f64, r_t: f64) -> Result<f64, AbstentionError> {
        if !fraction_f.is_finite() || !r_t.is_finite() {
            return Err(AbstentionError::NonFiniteInput);
        }
        if fraction_f < 0.0 || fraction_f > self.f_max || r_t < -1.0 {
            return Err(AbstentionError::DomainViolation);
        }
        self.steps += 1;
        if act && fraction_f > 0.0 {
            let mult = 1.0 + fraction_f * r_t;
            if !mult.is_finite() || mult <= 0.0 {
                return Err(AbstentionError::DomainViolation);
            }
            self.log_wealth += libm::log(mult);
            self.active_steps += 1;
        }
        Ok(self.log_wealth)
    }

    /// Ville threshold certification (`W_t >= 1 / alpha`).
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
    fn test_maxent_abstention_and_supermartingale_null() {
        let gate = MaxEntAbstentionGate::new(0.05, 0.02, 0.25).unwrap();
        let d_act = gate.evaluate(0.12, 0.03, 3.0, 0.50, 0.10).unwrap();
        assert!(d_act.act);
        assert!((d_act.kl_margin - 0.09).abs() <= 1e-12);
        assert!((d_act.ev_margin - 0.05).abs() <= 1e-12);

        let d_abs = gate.evaluate(0.06, 0.03, 3.0, 0.50, 0.10).unwrap();
        assert!(!d_abs.act);

        // Fail-closed checks
        assert!(gate.evaluate(f64::NAN, 0.01, 2.0, 0.5, 0.1).is_err());
        assert!(gate.evaluate(0.2, 0.01, 2.0, 0.5, 0.30).is_err());
        assert!(MaxEntAbstentionGate::new(0.05, 0.02, 1.0).is_err());

        // Exact martingale expectation under fair odds b=2, p=0.5: E[W_t] = 1
        let mut sm = FixedOddsSupermartingale::new(0.5).unwrap();
        let mut seed: u64 = 42;
        let mut sum_w = 0.0f64;
        let n_trials = 2000usize;
        for _ in 0..n_trials {
            let mut local = FixedOddsSupermartingale::new(0.5).unwrap();
            for _ in 0..10 {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let hit = ((seed >> 63) & 1) == 1;
                let r_t = if hit { 1.0 } else { -1.0 };
                local.update(true, 0.1, r_t).unwrap();
            }
            sum_w += local.wealth();
        }
        let mean_w = sum_w / (n_trials as f64);
        assert!((mean_w - 1.0).abs() < 0.08, "mean_w={mean_w}");

        // Verify strict positivity and domain enforcement
        sm.update(true, 0.5, -1.0).unwrap();
        assert!((sm.wealth() - 0.5).abs() <= 1e-12);
        assert!(sm.update(true, 0.5, -1.1).is_err());
    }
}
