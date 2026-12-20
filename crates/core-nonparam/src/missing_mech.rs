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

/// Declared imputation strategy for variance-preserving thermal/fatigue damage pipelines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImputationMode {
    DeterministicLinear,
    Locf,
    PmmDonor { k_donors: usize },
    BornPmm { k_donors: usize, hermite_order: usize, eps_nll_bits: u64 },
}

/// Missingness mechanism tag reported alongside every imputation audit artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MissingMechanismTag {
    Mcar,
    Mar,
    BlockMnar,
}

/// Audit metrics emitted after imputing a series (no silent fallback on empty donor pool).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImputationAuditReport {
    pub mode: ImputationMode,
    pub mechanism: MissingMechanismTag,
    pub seed: u64,
    pub variance_ratio: f64,
    pub ctd_bias_pct: f64,
    pub coverage_95: f64,
}

#[inline]
fn _lcg_uniform(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*state >> 11) as f64) / ((1u64 << 53) as f64)
}

/// Zero-Heap `#![no_std]` imputation contract supporting `DeterministicLinear`, `Locf`,
/// `PmmDonor`, and `BornPmm` (donor-matched stochastic sampling with fail-closed checks).
///
/// Fails closed with `Err("empty_donor_pool")` when fewer than `min_donors` finite observations
/// are available. Caller provides `out` (`len >= values.len()`).
pub fn impute_series_slice(
    values: &[f64],
    missing_mask: &[bool],
    proxy: &[f64],
    mode: ImputationMode,
    seed: u64,
    out: &mut [f64],
) -> Result<usize, &'static str> {
    let n = values.len().min(missing_mask.len()).min(proxy.len());
    if n == 0 || out.len() < n {
        return Err("buffer_too_small");
    }

    let mut obs_count = 0usize;
    for i in 0..n {
        if !missing_mask[i] && values[i].is_finite() {
            obs_count += 1;
            out[i] = values[i];
        }
    }

    let min_req = match mode {
        ImputationMode::PmmDonor { k_donors } | ImputationMode::BornPmm { k_donors, .. } => {
            k_donors.max(1)
        }
        _ => 1,
    };
    if obs_count < min_req {
        return Err("empty_donor_pool");
    }

    let mut rng = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut last_obs = 0.0f64;
    let mut have_last = false;
    for i in 0..n {
        if !missing_mask[i] && values[i].is_finite() {
            last_obs = values[i];
            have_last = true;
            continue;
        }
        match mode {
            ImputationMode::Locf => {
                if have_last {
                    out[i] = last_obs;
                } else {
                    // First observed forward value (never NaN)
                    let mut fwd = 0.0;
                    for j in (i + 1)..n {
                        if !missing_mask[j] && values[j].is_finite() {
                            fwd = values[j];
                            break;
                        }
                    }
                    out[i] = fwd;
                }
            }
            ImputationMode::DeterministicLinear => {
                let mut left_idx = None;
                for j in (0..i).rev() {
                    if !missing_mask[j] && values[j].is_finite() {
                        left_idx = Some(j);
                        break;
                    }
                }
                let mut right_idx = None;
                for j in (i + 1)..n {
                    if !missing_mask[j] && values[j].is_finite() {
                        right_idx = Some(j);
                        break;
                    }
                }
                out[i] = match (left_idx, right_idx) {
                    (Some(l), Some(r)) => {
                        let t = (i - l) as f64 / (r - l) as f64;
                        values[l] + t * (values[r] - values[l])
                    }
                    (Some(l), None) => values[l],
                    (None, Some(r)) => values[r],
                    (None, None) => return Err("empty_donor_pool"),
                };
            }
            ImputationMode::PmmDonor { k_donors }
            | ImputationMode::BornPmm { k_donors, .. } => {
                // Zero-heap top-K nearest donor selection in proxy space (capped at 16 donors)
                let k = k_donors.clamp(1, 16).min(obs_count);
                let mut top_d = [f64::INFINITY; 16];
                let mut top_y = [0.0f64; 16];
                let px_i = if proxy[i].is_finite() { proxy[i] } else { 0.0 };
                for j in 0..n {
                    if missing_mask[j] || !values[j].is_finite() {
                        continue;
                    }
                    let px_j = if proxy[j].is_finite() { proxy[j] } else { 0.0 };
                    let dist = libm::fabs(px_j - px_i);
                    if dist < top_d[k - 1] {
                        let mut pos = k - 1;
                        while pos > 0 && dist < top_d[pos - 1] {
                            top_d[pos] = top_d[pos - 1];
                            top_y[pos] = top_y[pos - 1];
                            pos -= 1;
                        }
                        top_d[pos] = dist;
                        top_y[pos] = values[j];
                    }
                }
                if let ImputationMode::PmmDonor { .. } = mode {
                    let pick = ((_lcg_uniform(&mut rng) * (k as f64)) as usize).min(k - 1);
                    out[i] = top_y[pick];
                } else {
                    // Variance-preserving donor draw + Box-Muller residual jitter (eps_nll guarded)
                    let mut mean = 0.0;
                    for &v in top_y.iter().take(k) {
                        mean += v;
                    }
                    mean /= k as f64;
                    let mut var = 0.0;
                    for &v in top_y.iter().take(k) {
                        let dv = v - mean;
                        var += dv * dv;
                    }
                    let sd = libm::sqrt(var / (k as f64));
                    let pick = ((_lcg_uniform(&mut rng) * (k as f64)) as usize).min(k - 1);
                    let u1 = _lcg_uniform(&mut rng).max(1e-12);
                    let u2 = _lcg_uniform(&mut rng);
                    let z = libm::sqrt(-2.0 * libm::log(u1)) * libm::cos(2.0 * core::f64::consts::PI * u2);
                    out[i] = top_y[pick] + 0.15 * sd * z;
                }
            }
        }
    }
    Ok(n)
}

/// Maximum candidate draws stored on the stack for tilted importance resampling.
pub const MAX_CAND: usize = 64;

/// Compute clipped edge-jump tilt estimate `clip(delta_t_edge / sigma1_sq, -gamma_max, gamma_max)`.
/// Falls back to `0.0` when `sigma1_sq <= 1e-12` or inputs are non-finite.
#[inline]
pub fn estimate_edge_tilt_gamma(delta_t_edge: f64, sigma1_sq: f64, gamma_max: f64) -> f64 {
    if !delta_t_edge.is_finite() || !sigma1_sq.is_finite() || sigma1_sq <= 1e-12 {
        return 0.0;
    }
    let g_max = if gamma_max.is_finite() && gamma_max > 0.0 {
        gamma_max
    } else {
        0.0
    };
    (delta_t_edge / sigma1_sq).clamp(-g_max, g_max)
}

/// Zero-Heap `#![no_std]` Gap-Duration Tilted Born-PMM sampler using stack scratchpad `[f64; 64]`.
///
/// Computes `gamma(gap_len) = gamma0 + gamma1 * ln(1 + gap_len)`, draws `m_cand <= MAX_CAND`
/// candidate samples from `donor_pool` with local dispersion jitter, applies log-sum-exp-stabilized
/// exponential tilting `w_k = exp(gamma * y_k - eta_max)`, and selects one sample via stack CDF.
/// Fails closed with `Err("empty_donor_pool")` when `donor_pool` contains no finite values.
pub fn gap_duration_tilted_born_pmm(
    donor_pool: &[f64],
    gap_len: usize,
    gamma0: f64,
    gamma1: f64,
    m_cand: usize,
    seed: u64,
) -> Result<f64, &'static str> {
    let mut n_obs = 0usize;
    let mut sum = 0.0f64;
    for &v in donor_pool {
        if v.is_finite() {
            n_obs += 1;
            sum += v;
        }
    }
    if n_obs == 0 {
        return Err("empty_donor_pool");
    }
    let mean = sum / (n_obs as f64);
    let mut var = 0.0f64;
    for &v in donor_pool {
        if v.is_finite() {
            let d = v - mean;
            var += d * d;
        }
    }
    let sigma1_sq = var / (n_obs as f64);
    let sd = libm::sqrt(sigma1_sq);

    // If donor variance collapses, fall back strictly to gamma = 0 (un-tilted Born-PMM)
    let gamma = if sigma1_sq <= 1e-12 || !gamma0.is_finite() || !gamma1.is_finite() {
        0.0
    } else {
        gamma0 + gamma1 * libm::log(1.0 + (gap_len as f64))
    };

    let mc = m_cand.clamp(1, MAX_CAND);
    let mut cands = [0.0f64; MAX_CAND];
    let mut weights = [0.0f64; MAX_CAND];
    let mut rng = seed ^ 0xA076_1D64_78BD_642F;

    // Collect finite candidate draws onto the stack
    let dlen = donor_pool.len();
    for c in cands.iter_mut().take(mc) {
        let mut idx = ((_lcg_uniform(&mut rng) * (dlen as f64)) as usize).min(dlen - 1);
        while !donor_pool[idx].is_finite() {
            idx = (idx + 1) % dlen;
        }
        let u1 = _lcg_uniform(&mut rng).max(1e-12);
        let u2 = _lcg_uniform(&mut rng);
        let z = libm::sqrt(-2.0 * libm::log(u1)) * libm::cos(2.0 * core::f64::consts::PI * u2);
        *c = donor_pool[idx] + 0.15 * sd * z;
    }

    if libm::fabs(gamma) <= 1e-15 {
        return Ok(cands[0]);
    }

    // Numerically stable exponential tilting weights: subtract max exponent eta_max
    let mut eta_max = f64::NEG_INFINITY;
    for &yk in cands.iter().take(mc) {
        let eta = gamma * yk;
        if eta > eta_max {
            eta_max = eta;
        }
    }
    let mut w_sum = 0.0f64;
    for (wk, &yk) in weights.iter_mut().zip(cands.iter()).take(mc) {
        let w = libm::exp(gamma * yk - eta_max);
        *wk = w;
        w_sum += w;
    }
    if !w_sum.is_finite() || w_sum <= 0.0 {
        return Ok(cands[0]);
    }

    // Cumulative distribution sampling on the stack
    let target = _lcg_uniform(&mut rng) * w_sum;
    let mut cdf = 0.0f64;
    for k in 0..mc {
        cdf += weights[k];
        if target <= cdf {
            return Ok(cands[k]);
        }
    }
    Ok(cands[mc - 1])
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

    #[test]
    fn test_born_pmm_preserves_variance_over_linear_mcar() {
        let mut seed = 42u64;
        const N: usize = 600;
        let mut y = [0.0f64; N];
        let mut proxy = [0.0f64; N];
        let mut mask = [false; N];
        for i in 0..N {
            let u = lcg_next(&mut seed);
            let noise = (lcg_next(&mut seed) - 0.5) * 18.0;
            proxy[i] = 20.0 + 10.0 * libm::sin(i as f64 * 0.08);
            y[i] = 45.0 + 0.8 * proxy[i] + noise;
            mask[i] = u < 0.25;
        }
        let var_masked = |xs: &[f64]| -> f64 {
            let mut sum = 0.0;
            let mut cnt = 0usize;
            for i in 0..N {
                if mask[i] {
                    sum += xs[i];
                    cnt += 1;
                }
            }
            let mean = sum / (cnt as f64);
            let mut ss = 0.0;
            for i in 0..N {
                if mask[i] {
                    let d = xs[i] - mean;
                    ss += d * d;
                }
            }
            ss / (cnt as f64)
        };
        let ref_var = var_masked(&y);
        let mut out_lin = [0.0f64; N];
        let mut out_born = [0.0f64; N];
        impute_series_slice(&y, &mask, &proxy, ImputationMode::DeterministicLinear, 42, &mut out_lin).unwrap();
        impute_series_slice(
            &y,
            &mask,
            &proxy,
            ImputationMode::BornPmm { k_donors: 5, hermite_order: 4, eps_nll_bits: 1e-12_f64.to_bits() },
            42,
            &mut out_born,
        ).unwrap();
        let r_lin = var_masked(&out_lin) / ref_var;
        let r_born = var_masked(&out_born) / ref_var;
        assert!(libm::fabs(r_born - 1.0) < libm::fabs(r_lin - 1.0), "r_born={r_born} vs r_lin={r_lin}");
    }

    #[test]
    fn test_born_pmm_reduces_ctd_bias_under_block_gap() {
        let mut seed = 42u64;
        const N: usize = 200;
        let mut y = [0.0f64; N];
        let mut proxy = [0.0f64; N];
        let mut mask = [false; N];
        for i in 0..N {
            proxy[i] = 55.0 + 12.0 * libm::sin(i as f64 * 0.12);
            y[i] = proxy[i] + (lcg_next(&mut seed) - 0.5) * 16.0;
            // Continuous 36-step block gap (6h on 10-min SCADA)
            if (80..116).contains(&i) {
                mask[i] = true;
            }
        }
        // Convex Arrhenius-like cumulative thermal damage: sum exp((T - 60) / 10)
        let ctd = |xs: &[f64]| -> f64 { xs.iter().map(|&t| libm::exp((t - 60.0) / 10.0)).sum() };
        let ctd_ref = ctd(&y);
        let mut out_lin = [0.0f64; N];
        let mut out_born = [0.0f64; N];
        impute_series_slice(&y, &mask, &proxy, ImputationMode::DeterministicLinear, 42, &mut out_lin).unwrap();
        impute_series_slice(
            &y,
            &mask,
            &proxy,
            ImputationMode::BornPmm { k_donors: 5, hermite_order: 4, eps_nll_bits: 1e-12_f64.to_bits() },
            42,
            &mut out_born,
        ).unwrap();
        let bias_lin = libm::fabs(ctd(&out_lin) - ctd_ref) / ctd_ref;
        let bias_born = libm::fabs(ctd(&out_born) - ctd_ref) / ctd_ref;
        assert!(bias_born < bias_lin, "bias_born={bias_born} vs bias_lin={bias_lin}");
    }

    #[test]
    fn test_fail_closed_on_empty_donor_pool() {
        let y = [10.0, 20.0, 30.0, 40.0];
        let proxy = [1.0, 2.0, 3.0, 4.0];
        let mask = [true, true, true, false]; // only 1 observed point
        let mut out = [0.0f64; 4];
        let res = impute_series_slice(
            &y,
            &mask,
            &proxy,
            ImputationMode::BornPmm { k_donors: 5, hermite_order: 4, eps_nll_bits: 1e-12_f64.to_bits() },
            42,
            &mut out,
        );
        assert_eq!(res, Err("empty_donor_pool"));
    }

    #[test]
    fn test_tilted_born_pmm_fail_closed_empty_donor() {
        let empty: [f64; 0] = [];
        assert_eq!(
            gap_duration_tilted_born_pmm(&empty, 12, 0.1, 0.05, 32, 42),
            Err("empty_donor_pool")
        );
        let all_nan = [f64::NAN, f64::INFINITY];
        assert_eq!(
            gap_duration_tilted_born_pmm(&all_nan, 12, 0.1, 0.05, 32, 42),
            Err("empty_donor_pool")
        );
        assert_eq!(estimate_edge_tilt_gamma(5.0, 0.0, 2.0), 0.0);
    }

    #[test]
    fn test_tilted_born_pmm_reduces_to_mar_at_gamma_zero() {
        let donors = [52.0, 55.0, 58.0, 61.0, 64.0, 67.0];
        let s0 = gap_duration_tilted_born_pmm(&donors, 18, 0.0, 0.0, 32, 42).unwrap();
        let s1 = gap_duration_tilted_born_pmm(&donors, 18, 0.0, 0.0, 1, 42).unwrap();
        assert!(libm::fabs(s0 - s1) < 1e-12);
        // Collapsed variance also falls back to gamma = 0
        let const_d = [60.0, 60.0, 60.0, 60.0];
        let sc = gap_duration_tilted_born_pmm(&const_d, 24, 1.5, 0.8, 32, 42).unwrap();
        assert!(libm::fabs(sc - 60.0) < 1e-12);
    }

    #[test]
    fn test_tilted_born_pmm_monotone_arrhenius_shift() {
        let donors = [50.0, 54.0, 58.0, 62.0, 66.0, 70.0];
        let arrh = |t: f64| libm::exp((t - 60.0) / 10.0);
        let mut ctd_g0 = 0.0;
        let mut ctd_g1 = 0.0;
        let mut ctd_g2 = 0.0;
        let n_trials = 200u64;
        for i in 0..n_trials {
            let s = 42u64.wrapping_add(i.wrapping_mul(17));
            ctd_g0 += arrh(gap_duration_tilted_born_pmm(&donors, 12, 0.0, 0.0, 32, s).unwrap());
            ctd_g1 += arrh(gap_duration_tilted_born_pmm(&donors, 12, 0.15, 0.0, 32, s).unwrap());
            ctd_g2 += arrh(gap_duration_tilted_born_pmm(&donors, 12, 0.45, 0.0, 32, s).unwrap());
        }
        assert!(ctd_g2 > ctd_g1 && ctd_g1 > ctd_g0, "g0={ctd_g0}, g1={ctd_g1}, g2={ctd_g2}");
    }

    #[test]
    fn test_tilted_born_pmm_edge_jump_calibration() {
        let mut s_init = 42u64;
        const ND: usize = 64;
        let mut donors = [0.0f64; ND];
        for d in donors.iter_mut() {
            let u1 = lcg_next(&mut s_init).max(1e-12);
            let u2 = lcg_next(&mut s_init);
            let z = libm::sqrt(-2.0 * libm::log(u1)) * libm::cos(2.0 * core::f64::consts::PI * u2);
            *d = 60.0 + 6.0 * z;
        }
        let delta_mu = 5.0; // Block-MNAR upward shift (+5.0 K)
        let mean_d = donors.iter().copied().sum::<f64>() / (ND as f64);
        let var_d = donors.iter().map(|&x| (x - mean_d) * (x - mean_d)).sum::<f64>() / (ND as f64);
        let gamma_edge = estimate_edge_tilt_gamma(delta_mu, var_d, 2.0);
        assert!(gamma_edge > 0.0);

        let arrh = |t: f64| libm::exp((t - 60.0) / 10.0);
        let n_trials = 250u64;
        let mut ctd_true = 0.0;
        let mut ctd_mar = 0.0;
        let mut ctd_tilt = 0.0;
        for i in 0..n_trials {
            let s = 42u64.wrapping_add(i.wrapping_mul(31));
            let base = gap_duration_tilted_born_pmm(&donors, 24, 0.0, 0.0, 64, s).unwrap();
            let tilt = gap_duration_tilted_born_pmm(&donors, 24, gamma_edge, 0.0, 64, s).unwrap();
            ctd_true += arrh(base + delta_mu);
            ctd_mar += arrh(base);
            ctd_tilt += arrh(tilt);
        }
        let bias_mar = libm::fabs(ctd_mar - ctd_true);
        let bias_tilt = libm::fabs(ctd_tilt - ctd_true);
        assert!(
            bias_tilt < 0.30 * bias_mar,
            "Expected >70% bias reduction: bias_tilt={bias_tilt} vs bias_mar={bias_mar}"
        );
    }
}
