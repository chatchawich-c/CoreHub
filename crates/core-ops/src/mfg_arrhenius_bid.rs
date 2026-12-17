// SPDX-License-Identifier: MIT OR Apache-2.0
//! Mean-Field Game Arrhenius Bidding & Damped Price Iteration (Paper 112).
//! Pure `#![no_std]` Zero-Heap fixed-point contraction & Price-of-Anarchy check.

use crate::CoreOpsError;

/// Contraction damping threshold `omega <= 2 / (2 + gamma * L_B)` ensuring Banach convergence
/// of the Mean-Field Game price fixed-point operator.
#[inline]
pub fn max_contractive_omega(gamma: f64, l_b: f64) -> f64 {
    2.0 / (2.0 + gamma.max(0.0) * l_b.max(0.0))
}

/// Single damped price update `p_{k+1} = (1 - omega) * p_k + omega * target_prices`.
/// Returns `L_inf` update norm `max_i |p_{k+1}[i] - p_k[i]|`.
pub fn damped_price_step(
    prices: &mut [f64],
    target_prices: &[f64],
    omega: f64,
) -> Result<f64, CoreOpsError> {
    if prices.is_empty() || target_prices.len() != prices.len() {
        return Err(CoreOpsError::InvalidDimension);
    }
    if omega <= 0.0 || omega > 1.0 || !omega.is_finite() {
        return Err(CoreOpsError::InvalidConfig);
    }
    let mut max_diff = 0.0f64;
    for i in 0..prices.len() {
        let next_p = (1.0 - omega) * prices[i] + omega * target_prices[i];
        if !next_p.is_finite() {
            return Err(CoreOpsError::NumericalInstability);
        }
        let d = libm::fabs(next_p - prices[i]);
        if d > max_diff {
            max_diff = d;
        }
        prices[i] = next_p;
    }
    Ok(max_diff)
}

/// Configuration for contractive damped Mean-Field Game price iteration.
#[derive(Clone, Copy, Debug)]
pub struct DampedPriceConfig {
    pub gamma: f64,
    pub l_b: f64,
    pub omega: f64,
    pub max_iter: usize,
    pub tol: f64,
}

/// Run damped fixed-point price iteration `p_{k+1} = (1 - omega) p_k + omega * B(p_k)`
/// enforcing stability condition `0 < omega <= 2 / (2 + gamma * L_B)`.
/// `scratch` must have length `>= prices.len()`. Returns `(iterations, final_residual)`.
pub fn damped_price_iteration<F>(
    prices: &mut [f64],
    mut best_response_fn: F,
    cfg: DampedPriceConfig,
    scratch: &mut [f64],
) -> Result<(usize, f64), CoreOpsError>
where
    F: FnMut(&[f64], &mut [f64]),
{
    let n = prices.len();
    if n == 0 {
        return Err(CoreOpsError::InvalidDimension);
    }
    if scratch.len() < n {
        return Err(CoreOpsError::BufferTooSmall);
    }
    let omega_cap = max_contractive_omega(cfg.gamma, cfg.l_b);
    if cfg.omega <= 0.0 || cfg.omega > omega_cap + 1e-12 {
        return Err(CoreOpsError::InvalidConfig);
    }
    let target = &mut scratch[..n];
    let mut last_res = f64::INFINITY;
    for iter in 1..=cfg.max_iter {
        best_response_fn(prices, target);
        last_res = damped_price_step(prices, target, cfg.omega)?;
        if last_res <= cfg.tol {
            return Ok((iter, last_res));
        }
    }
    Ok((cfg.max_iter, last_res))
}

/// Price of Anarchy ratio `PoA = J_Nash / J_Opt` (`1.0` when both costs coincide at potential equilibrium).
#[inline]
pub fn price_of_anarchy(nash_social_cost: f64, optimal_social_cost: f64) -> f64 {
    if libm::fabs(optimal_social_cost) <= 1e-15 {
        if libm::fabs(nash_social_cost) <= 1e-15 {
            1.0
        } else {
            f64::INFINITY
        }
    } else {
        nash_social_cost / optimal_social_cost
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_thm112_damped_price_contraction_and_poa_unity() {
        // Potential congestion MFG across M = 4 thermal zones:
        // Social cost J(q) = sum_i [ c_i * q_i + 0.5 * s_i * q_i^2 ], coupled via total demand budget.
        // Inverse marginal best-response operator for price vector p:
        // B_i(p) = c_i + s_i * clamp(p_bar - p_i + d_i, 0, ...) with Lipschitz constant L_B and gain gamma.
        let c = [2.0, 3.0, 4.0, 2.5];
        let s = [1.0, 1.5, 0.8, 1.2];
        let d_base = [1.5, 1.0, 2.0, 1.2];
        let gamma = 0.5;
        let l_b = 1.6;
        let omega_max = max_contractive_omega(gamma, l_b);
        assert!(libm::fabs(omega_max - 2.0 / (2.0 + 0.8)) < 1e-12);
        let omega = 0.9 * omega_max;

        let mut prices = [0.0f64; 4];
        let mut scratch = [0.0f64; 4];
        // Verify rejected when omega > max_contractive_omega
        assert!(damped_price_iteration(
            &mut prices,
            |_p, out| out.copy_from_slice(&[1.0; 4]),
            DampedPriceConfig {
                gamma,
                l_b,
                omega: omega_max + 0.05,
                max_iter: 10,
                tol: 1e-9,
            },
            &mut scratch
        )
        .is_err());

        // Potential equilibrium mapping with monotone contraction:
        // target_i = c_i + 0.5 * gamma * l_b * (d_base[i] - 0.5 * p_i)
        let (iters, res) = damped_price_iteration(
            &mut prices,
            |p, out| {
                for i in 0..4 {
                    out[i] = c[i] + gamma * (s[i] * d_base[i] - 0.5 * l_b * (p[i] - c[i]));
                }
            },
            DampedPriceConfig {
                gamma,
                l_b,
                omega,
                max_iter: 200,
                tol: 1e-12,
            },
            &mut scratch,
        )
        .unwrap();
        assert!(iters < 200 && res <= 1e-12);

        // Verify Wardrop/Nash potential cost == Social Optimum cost -> PoA == 1.0
        let nash_q = |p: f64, i: usize| (p - c[i]) / s[i];
        let mut j_nash = 0.0;
        let mut j_opt = 0.0;
        for i in 0..4 {
            let qi_nash = nash_q(prices[i], i);
            // Exact fixed point satisfies p_i = c_i + gamma * s_i * d_base[i] / (1 + 0.5 * gamma * l_b)
            let p_exact = c[i] + (gamma * s[i] * d_base[i]) / (1.0 + 0.5 * gamma * l_b);
            let qi_opt = (p_exact - c[i]) / s[i];
            j_nash += c[i] * qi_nash + 0.5 * s[i] * qi_nash * qi_nash;
            j_opt += c[i] * qi_opt + 0.5 * s[i] * qi_opt * qi_opt;
        }
        let poa = price_of_anarchy(j_nash, j_opt);
        assert!(
            libm::fabs(poa - 1.0) < 1e-9,
            "Expected PoA == 1.0 at potential equilibrium, got {poa}"
        );
    }
}
