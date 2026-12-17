// SPDX-License-Identifier: MIT OR Apache-2.0
//! Thermodynamic Speed Limits for Total Variation & Wasserstein-1 (Paper 102).
//! Pure `#![no_std]` Zero-Heap arithmetic via `libm`. Handles `sigma = f64::INFINITY` cleanly.

use crate::CoreOpsError;

/// Exact Total Variation distance `0.5 * sum |p_i - q_i|` clamped to `[0.0, 1.0]`.
#[inline]
pub fn total_variation_distance(p: &[f64], q: &[f64]) -> Result<f64, CoreOpsError> {
    if p.len() != q.len() || p.is_empty() {
        return Err(CoreOpsError::InvalidDimension);
    }
    let mut s = 0.0;
    for i in 0..p.len() {
        s += libm::fabs(p[i] - q[i]);
    }
    Ok((0.5 * s).clamp(0.0, 1.0))
}

/// Shiraishi–Funo–Saito entropic Total Variation speed limit (minimum time tau):
/// `tau >= 2 * d_TV^2 / (sigma * mean_activity_rate)`.
/// When entropy production `sigma` is infinite (`sigma == f64::INFINITY`, irreversible jump),
/// returns `0.0` (the entropic lower bound becomes vacuous).
#[inline]
pub fn tv_speed_limit(tv_dist: f64, sigma: f64, mean_activity_rate: f64) -> f64 {
    let d = tv_dist.clamp(0.0, 1.0);
    if d <= 0.0 || !sigma.is_finite() || sigma <= 0.0 || mean_activity_rate <= 0.0 {
        return 0.0;
    }
    if !mean_activity_rate.is_finite() {
        return 0.0;
    }
    (2.0 * d * d) / (sigma * mean_activity_rate)
}

/// Forward Shiraishi–Funo–Saito TV distance upper bound given total entropy production `sigma >= 0`
/// and total dynamical activity `activity >= 0`: `min(1, sqrt(sigma * activity / 2))`.
#[inline]
pub fn tv_distance_upper_bound(sigma: f64, total_activity: f64) -> f64 {
    if sigma < 0.0 || total_activity < 0.0 {
        return 0.0;
    }
    if !sigma.is_finite() || !total_activity.is_finite() {
        return 1.0;
    }
    libm::sqrt(0.5 * sigma * total_activity).min(1.0)
}

/// Wasserstein-1 entropic speed limit (minimum time `tau` to traverse `w1_dist`):
/// `tau >= W_1^2 / (edge_diffusivity * sigma)`.
/// Returns `0.0` safely without `NaN` when `sigma = f64::INFINITY` (irreversible transition).
#[inline]
pub fn w1_entropic_speed_limit(w1_dist: f64, sigma: f64, edge_diffusivity: f64) -> f64 {
    let w = libm::fabs(w1_dist);
    if w <= 0.0 || !sigma.is_finite() || sigma <= 0.0 || edge_diffusivity <= 0.0 {
        return 0.0;
    }
    if !edge_diffusivity.is_finite() {
        return 0.0;
    }
    (w * w) / (sigma * edge_diffusivity)
}

/// Irreversible Wasserstein-1 activity speed limit (Paper 102):
/// `tau >= W_1 / (total_activity_rate * max_step_len)`.
/// Independent of entropy production `sigma`: remains strictly informative even at `sigma = f64::INFINITY`.
#[inline]
pub fn w1_irreversible_activity_limit(
    w1_dist: f64,
    total_activity_rate: f64,
    max_step_len: f64,
) -> f64 {
    let w = libm::fabs(w1_dist);
    if w <= 0.0
        || total_activity_rate <= 0.0
        || max_step_len <= 0.0
        || !total_activity_rate.is_finite()
        || !max_step_len.is_finite()
    {
        return 0.0;
    }
    w / (total_activity_rate * max_step_len)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_thermo_speed_limit_reversible_and_infinite_sigma() {
        // Discrete 3-state shift along unit line: p0 = [1, 0, 0] -> p1 = [0, 0.2, 0.8]
        let p0 = [1.0, 0.0, 0.0];
        let p1 = [0.0, 0.2, 0.8];
        let tv = total_variation_distance(&p0, &p1).unwrap();
        assert!(libm::fabs(tv - 1.0) < 1e-12);
        // W1 along line {0, 1, 2}: |E[X_1] - E[X_0]| = 0*0 + 1*0.2 + 2*0.8 = 1.8
        let w1 = 1.8;

        // Finite reversible regime (tau_actual = 2.0, total activity = 2.4 -> rate = 1.2, sigma = 4.0)
        let tau_actual = 2.0;
        let rate = 1.2;
        let sigma_fin = 4.0;
        let tv_lim = tv_speed_limit(tv, sigma_fin, rate);
        let w1_ent = w1_entropic_speed_limit(w1, sigma_fin, 1.0);
        let w1_act = w1_irreversible_activity_limit(w1, rate, 1.0);
        assert!(tv_lim > 0.0 && tv_lim <= tau_actual);
        assert!(w1_ent > 0.0 && w1_ent <= tau_actual);
        assert!(w1_act > 0.0 && w1_act <= tau_actual);
        assert!(tv <= tv_distance_upper_bound(sigma_fin, rate * tau_actual) + 1e-12);

        // Irreversible unidirectional jump regime (Sigma = f64::INFINITY):
        // Entropic limits collapse cleanly to 0.0 (no NaN!), while irreversible activity limit stays > 0.
        let tv_inf = tv_speed_limit(tv, f64::INFINITY, rate);
        let w1_inf = w1_entropic_speed_limit(w1, f64::INFINITY, 1.0);
        let tv_cap = tv_distance_upper_bound(f64::INFINITY, rate * tau_actual);
        assert!(tv_inf == 0.0 && tv_inf.is_finite());
        assert!(w1_inf == 0.0 && w1_inf.is_finite());
        assert!(libm::fabs(tv_cap - 1.0) < 1e-12);
        assert!(w1_act > 1.0 && w1_act <= tau_actual);
    }
}
