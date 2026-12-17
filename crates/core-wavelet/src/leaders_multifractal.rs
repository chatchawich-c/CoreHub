// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wavelet Leaders, Structure Functions `S^L(j, q)`, Log-Cumulants `(c1, c2, c3)`,
//! Intermittency Flatness `F(j)`, and Super-Quadratic Arrhenius Surplus Bounds (Paper 118).
//! Pure `#![no_std]` Zero-Heap arithmetic via `libm`.

use core_nonparam::thermal_logq::arrhenius_rate;
use core_ops::CoreOpsError;

/// Exact 4th derivative of `f(T) = exp(-c / T)`:
/// `f^(4)(T) = c (c^3 - 12 c^2 T + 36 c T^2 - 24 T^3) / T^8 * exp(-c / T)`.
/// Strictly positive on `(0, c / 8]`.
#[inline]
pub fn arrhenius_fourth_derivative(temp: f64, c_activation: f64) -> f64 {
    if temp <= 1e-15 || c_activation <= 0.0 {
        return 0.0;
    }
    let t2 = temp * temp;
    let t4 = t2 * t2;
    let t8 = t4 * t4;
    let c2 = c_activation * c_activation;
    let c3 = c2 * c_activation;
    let poly = c3 - 12.0 * c2 * temp + 36.0 * c_activation * t2 - 24.0 * t2 * temp;
    (c_activation * poly / t8) * arrhenius_rate(temp, c_activation)
}

/// Super-quadratic multifractal Arrhenius surplus bounds `(lo, hi)` when temperature
/// fluctuations have variance `sigma2` and 4th-order flatness `flatness = S^L(j,4)/S^L(j,2)^2`
/// over `[t_min, t_max] subset (0, c_activation / 8]`.
pub fn super_quadratic_arrhenius_surplus_bounds(
    t_min: f64,
    t_max: f64,
    sigma2: f64,
    flatness: f64,
    c_activation: f64,
) -> Result<(f64, f64), CoreOpsError> {
    if t_min <= 0.0
        || t_max < t_min
        || t_max > c_activation / 8.0 + 1e-12
        || sigma2 < 0.0
        || flatness < 1.0
    {
        return Err(CoreOpsError::InvalidConfig);
    }
    let f4_lo = arrhenius_fourth_derivative(t_min, c_activation).max(0.0);
    let f4_hi = arrhenius_fourth_derivative(t_max, c_activation).max(f4_lo);
    let kurt_excess = (flatness - 1.0) * sigma2 * sigma2 / 24.0;
    Ok((f4_lo * kurt_excess, f4_hi * kurt_excess))
}

/// Compute orthogonal Haar wavelet detail magnitudes across dyadic scales `1..=max_scale`
/// and construct Wavelet Leaders `L(j, k) = sup_{j'<=j, 3-nbhd} |d(j', k')|` in Zero-Heap `leaders_out`.
/// `signal` length `n` must be `>= 2^(max_scale)` and power of 2; `scratch` needs `>= 2 * n`.
/// Writes leaders packed as `[scale 1 (n/2) | scale 2 (n/4) | ... | scale J (n/2^J)]`.
pub fn compute_haar_wavelet_leaders(
    signal: &[f64],
    max_scale: usize,
    leaders_out: &mut [f64],
    scratch: &mut [f64],
) -> Result<usize, CoreOpsError> {
    let n = signal.len();
    if max_scale == 0 || n < (1usize << max_scale) || !n.is_power_of_two() {
        return Err(CoreOpsError::InvalidDimension);
    }
    // Total detail/leader coefficients = n - n / 2^max_scale < n
    let total_coeffs = n - (n >> max_scale);
    if leaders_out.len() < total_coeffs || scratch.len() < 2 * n {
        return Err(CoreOpsError::BufferTooSmall);
    }
    let (approx, detail_flat) = scratch.split_at_mut(n);
    approx.copy_from_slice(signal);

    let inv_sqrt2 = core::f64::consts::FRAC_1_SQRT_2;
    let mut cur_n = n;
    let mut offset = 0usize;
    let mut scale_offsets = [0usize; 32];
    let mut scale_lens = [0usize; 32];

    for j in 0..max_scale {
        let next_n = cur_n >> 1;
        scale_offsets[j] = offset;
        scale_lens[j] = next_n;
        for k in 0..next_n {
            let s = (approx[2 * k] + approx[2 * k + 1]) * inv_sqrt2;
            let d = (approx[2 * k] - approx[2 * k + 1]) * inv_sqrt2;
            approx[k] = s;
            detail_flat[offset + k] = libm::fabs(d);
        }
        offset += next_n;
        cur_n = next_n;
    }

    // Build Wavelet Leaders L(j, k) over dyadic sub-tree + 3-interval spatial neighborhood
    for j in 0..max_scale {
        let len_j = scale_lens[j];
        let out_off = scale_offsets[j];
        for k in 0..len_j {
            let mut max_val = 0.0f64;
            for jp in 0..=j {
                let factor = 1usize << (j - jp);
                let jp_off = scale_offsets[jp];
                let jp_len = scale_lens[jp];
                let k_lo = k.saturating_sub(1) * factor;
                let k_hi = ((k + 2) * factor).min(jp_len);
                for kp in k_lo..k_hi {
                    let v = detail_flat[jp_off + kp];
                    if v > max_val {
                        max_val = v;
                    }
                }
            }
            leaders_out[out_off + k] = max_val;
        }
    }
    Ok(total_coeffs)
}

/// Evaluate multifractal structure function `S^L(j, q) = mean_k (L(j, k)^q)` and flatness
/// `F(j) = S^L(j, 4) / S^L(j, 2)^2` for a single leader slice `leaders_j`.
#[inline]
pub fn leader_structure_and_flatness(leaders_j: &[f64], q: f64) -> (f64, f64) {
    if leaders_j.is_empty() {
        return (0.0, 1.0);
    }
    let nf = leaders_j.len() as f64;
    let mut sum_q = 0.0;
    let mut sum_2 = 0.0;
    let mut sum_4 = 0.0;
    for &l in leaders_j {
        let l_pos = l.max(1e-12);
        sum_q += libm::pow(l_pos, q);
        let l2 = l_pos * l_pos;
        sum_2 += l2;
        sum_4 += l2 * l2;
    }
    let sq = sum_q / nf;
    let s2 = sum_2 / nf;
    let s4 = sum_4 / nf;
    let flatness = if s2 > 1e-15 { s4 / (s2 * s2) } else { 1.0 };
    (sq, flatness)
}

/// Multifractal log-cumulants `(c1, c2, c3)` extracted by OLS regression of empirical
/// log-leader cumulants `C_p(j)` (`p = 1, 2, 3`) against `j * ln(2)` across scales `j1..=j2`.
pub fn estimate_log_cumulants(
    n_signal: usize,
    leaders_packed: &[f64],
    j1: usize,
    j2: usize,
) -> Result<(f64, f64, f64), CoreOpsError> {
    if j1 == 0 || j2 <= j1 || !n_signal.is_power_of_two() || n_signal < (1usize << j2) {
        return Err(CoreOpsError::InvalidDimension);
    }
    let m = (j2 - j1 + 1) as f64;
    let ln2 = core::f64::consts::LN_2;

    let mut x_vals = [0.0f64; 32];
    let mut c1_vals = [0.0f64; 32];
    let mut c2_vals = [0.0f64; 32];
    let mut c3_vals = [0.0f64; 32];
    let cnt = j2 - j1 + 1;
    if cnt > 32 {
        return Err(CoreOpsError::InvalidDimension);
    }

    // Reconstruct packed offsets cleanly
    let mut off = 0usize;
    for j in 1..j1 {
        off += n_signal >> j;
    }
    for j in j1..=j2 {
        let len_j = n_signal >> j;
        let slice = &leaders_packed[off..off + len_j];
        off += len_j;

        let nj = len_j as f64;
        let mut m1 = 0.0;
        for &l in slice {
            m1 += libm::log(l.max(1e-12));
        }
        m1 /= nj;

        let mut m2 = 0.0;
        let mut m3 = 0.0;
        for &l in slice {
            let d = libm::log(l.max(1e-12)) - m1;
            let d2 = d * d;
            m2 += d2;
            m3 += d2 * d;
        }
        let idx = j - j1;
        x_vals[idx] = (j as f64) * ln2;
        c1_vals[idx] = m1;
        c2_vals[idx] = m2 / nj;
        c3_vals[idx] = m3 / nj;
    }

    let ols_slope = |y: &[f64]| {
        let xm: f64 = x_vals[..cnt].iter().sum::<f64>() / m;
        let ym: f64 = y[..cnt].iter().sum::<f64>() / m;
        let mut num = 0.0;
        let mut den = 0.0;
        for idx in 0..cnt {
            let dx = x_vals[idx] - xm;
            num += dx * (y[idx] - ym);
            den += dx * dx;
        }
        if den <= 1e-15 {
            0.0
        } else {
            num / den
        }
    };

    Ok((
        ols_slope(&c1_vals),
        ols_slope(&c2_vals),
        ols_slope(&c3_vals),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lcg_next;

    #[test]
    fn test_leaders_c2_nonpositive_and_arrhenius_4th_deriv_positive() {
        // 1) Verify exact f^(4)(T) > 0 across (0, c / 8] and numerical 4th-order finite difference match
        let c = 80.0;
        for k in 1..=20 {
            let t = ((k as f64) / 20.0) * (c / 8.0);
            let f4 = arrhenius_fourth_derivative(t, c);
            assert!(
                f4 > 0.0 && f4.is_finite(),
                "Expected f^(4)(T) > 0 at T={t} <= c/8={}: got {f4}",
                c / 8.0
            );
        }
        let t_chk = 7.5;
        let h = 0.05;
        let num_f4 = (arrhenius_rate(t_chk + 2.0 * h, c) - 4.0 * arrhenius_rate(t_chk + h, c)
            + 6.0 * arrhenius_rate(t_chk, c)
            - 4.0 * arrhenius_rate(t_chk - h, c)
            + arrhenius_rate(t_chk - 2.0 * h, c))
            / (h * h * h * h);
        let ana_f4 = arrhenius_fourth_derivative(t_chk, c);
        assert!(libm::fabs(num_f4 - ana_f4) / ana_f4 < 1e-2);

        // 2) Multifractal random binomial cascade (SEED = 42): true c2 <= 0 + flatness F(j) >= 1
        const N: usize = 512;
        let mut seed = 42u64;
        let mut cascade = [1.0f64; N];
        let mut seg = N;
        while seg >= 2 {
            let half = seg / 2;
            let mut start = 0usize;
            while start < N {
                // Random skewed cascade weights w1 + w2 = 1 -> strictly intermittent (c2 < 0)
                let p = 0.25 + 0.15 * lcg_next(&mut seed);
                for slot in &mut cascade[start..start + half] {
                    *slot *= 2.0 * p;
                }
                for slot in &mut cascade[start + half..start + seg] {
                    *slot *= 2.0 * (1.0 - p);
                }
                start += seg;
            }
            seg = half;
        }

        // Convert to integrated fractional Brownian-like / cumulative cascade for Wavelet Leaders
        let mut profile = [0.0f64; N];
        let mut acc = 0.0;
        for i in 0..N {
            acc += cascade[i];
            profile[i] = acc;
        }

        let max_scale = 5;
        let mut leaders = [0.0f64; N];
        let mut scratch = [0.0f64; 2 * N];
        let total =
            compute_haar_wavelet_leaders(&profile, max_scale, &mut leaders, &mut scratch).unwrap();
        assert_eq!(total, N - (N >> max_scale));

        let (c1, c2, c3) = estimate_log_cumulants(N, &leaders[..total], 1, 5).unwrap();
        assert!(c1.is_finite() && c3.is_finite());
        assert!(
            c2 <= 1e-12,
            "Expected multifractal intermittency c2 <= 0 on cascade, got c2={c2}"
        );

        let len_s1 = N >> 1;
        let (s2, flat) = leader_structure_and_flatness(&leaders[..len_s1], 2.0);
        assert!(s2 > 0.0 && flat >= 1.0);

        let (sur_lo, sur_hi) =
            super_quadratic_arrhenius_surplus_bounds(4.0, 9.5, 0.25, flat, c).unwrap();
        assert!(sur_lo > 0.0 && sur_lo <= sur_hi);
    }
}
