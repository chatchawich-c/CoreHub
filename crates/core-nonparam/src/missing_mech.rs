// SPDX-License-Identifier: MIT OR Apache-2.0
//! Informative Missingness, Shadow Sheaf & MNAR Tilting Tipping-Point Bounds (Paper 121).
//! Pure `#![no_std]` Zero-Heap arithmetic via `libm`.

use crate::chatterjee::{azadkia_chatterjee_tn_slice, chatterjee_xi_slice};
use crate::pw_ad::runs_test;

/// Stage 1 MCAR diagnostic combining Wald-Wolfowitz Runs Test `(z_runs, p_runs)` on `missing_mask`
/// with Chatterjee rank dependence `xi_n(aux, missing_mask)`.
/// Requires `scratch.len() >= 5 * min(missing_mask.len(), aux.len())`.
pub fn diagnose_mcar_chatterjee_runs(
    missing_mask: &[bool],
    aux: &[f64],
    scratch: &mut [f64],
) -> (f64, f64, f64) {
    let (z_runs, p_runs, _) = runs_test(missing_mask);
    let n = missing_mask.len().min(aux.len());
    if n < 3 || scratch.len() < 5 * n {
        return (z_runs, p_runs, 0.0);
    }
    let (mask_f64, rest) = scratch.split_at_mut(n);
    for i in 0..n {
        mask_f64[i] = if missing_mask[i] { 1.0 } else { 0.0 };
    }
    let xi = chatterjee_xi_slice(&aux[..n], mask_f64, rest);
    (z_runs, p_runs, xi)
}

/// Stage 2 MNAR shadow-sheaf test via Azadkia-Chatterjee conditional rank dependence
/// `T_n(missing_mask, y_proxy | z_cond)`. Positive values indicate residual dependence
/// of dropout on target signal beyond observed covariates `z_cond`.
/// Requires `scratch.len() >= (5 + z_cond.len()) * min(y_proxy.len(), missing_mask.len())`.
pub fn test_mnar_shadow_sheaf(
    y_proxy: &[f64],
    missing_mask: &[bool],
    z_cond: &[&[f64]],
    scratch: &mut [f64],
) -> f64 {
    let n = y_proxy.len().min(missing_mask.len());
    if n < 4 || scratch.len() < (5 + z_cond.len()) * n {
        return 0.0;
    }
    let (mask_f64, rest) = scratch.split_at_mut(n);
    for i in 0..n {
        mask_f64[i] = if missing_mask[i] { 1.0 } else { 0.0 };
    }
    azadkia_chatterjee_tn_slice(mask_f64, &y_proxy[..n], z_cond, rest)
}

/// Boundary dropout hazard diagnostic: compares probability that an observed point exceeding
/// `boundary_threshold` immediately precedes missingness (`t` observed & > thresh, `t+1` missing)
/// against baseline exceedance probability across observed points.
/// Returns `(pre_dropout_hazard_rate, baseline_exceedance_rate)`.
pub fn pre_dropout_boundary_hazard(
    values: &[f64],
    missing_mask: &[bool],
    boundary_threshold: f64,
) -> (f64, f64) {
    let n = values.len().min(missing_mask.len());
    if n < 2 {
        return (0.0, 0.0);
    }
    let mut pre_drop_total = 0usize;
    let mut pre_drop_hit = 0usize;
    let mut base_total = 0usize;
    let mut base_hit = 0usize;

    for i in 0..n {
        if !missing_mask[i] && values[i].is_finite() {
            base_total += 1;
            let hit = values[i] >= boundary_threshold;
            if hit {
                base_hit += 1;
            }
            if i + 1 < n && missing_mask[i + 1] {
                pre_drop_total += 1;
                if hit {
                    pre_drop_hit += 1;
                }
            }
        }
    }
    let pre_rate = if pre_drop_total == 0 {
        0.0
    } else {
        pre_drop_hit as f64 / pre_drop_total as f64
    };
    let base_rate = if base_total == 0 {
        0.0
    } else {
        base_hit as f64 / base_total as f64
    };
    (pre_rate, base_rate)
}

/// Paper 121 Theorem: Minimum exponential-tilting MNAR sensitivity parameter `|gamma_crit|`
/// required to overturn a decision margin `delta_dec`:
/// `|gamma_crit| >= 4 * |delta_dec| / (p_miss * h_range * y_range)`.
#[inline]
pub fn mnar_tilting_tipping_point(delta_dec: f64, p_miss: f64, h_range: f64, y_range: f64) -> f64 {
    let denom = (p_miss.clamp(0.0, 1.0) * libm::fabs(h_range) * libm::fabs(y_range)).max(1e-15);
    (4.0 * libm::fabs(delta_dec)) / denom
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_next(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((*state >> 11) as f64) / ((1u64 << 53) as f64)
    }

    #[test]
    fn test_mnar_shadow_tipping_point_and_pre_dropout_hazard() {
        // Exact analytical tipping point inequality
        let gamma_crit = mnar_tilting_tipping_point(0.15, 0.25, 2.0, 4.0);
        let expected = 4.0 * 0.15 / (0.25 * 2.0 * 4.0);
        assert!(libm::fabs(gamma_crit - expected) < 1e-12);

        // Pre-dropout boundary hazard test with SEED = 42 + deterministic saturation censor
        let mut seed = 42u64;
        const N: usize = 120;
        let mut vals = [0.0f64; N];
        let mut aux = [0.0f64; N];
        let mut mask = [false; N];
        for i in 0..N {
            aux[i] = (i as f64) / (N as f64);
            vals[i] = 0.2 + 0.9 * lcg_next(&mut seed);
            if i > 0 && vals[i - 1] >= 0.95 {
                mask[i] = true; // saturation dropout right after high reading
            }
        }
        let (pre_h, base_h) = pre_dropout_boundary_hazard(&vals, &mask, 0.95);
        assert!(pre_h > base_h && pre_h >= 0.99);

        let mut scratch = [0.0f64; 6 * N];
        let (z_runs, p_runs, xi) = diagnose_mcar_chatterjee_runs(&mask, &aux, &mut scratch);
        assert!(z_runs.is_finite() && (0.0..=1.0).contains(&p_runs) && xi.is_finite());

        // Shadow test: conditional on aux, mask depends strongly on lagged boundary exceedance
        let mut lagged = [0.0f64; N];
        lagged[1..N].copy_from_slice(&vals[..(N - 1)]);
        let tn = test_mnar_shadow_sheaf(&lagged, &mask, &[&aux], &mut scratch);
        assert!(tn > 0.2, "Expected positive MNAR shadow T_n, got {tn}");
    }
}
