// SPDX-License-Identifier: MIT OR Apache-2.0
//! Thermal Log-Q & Octave Jensen Attribution below Critical Curvature Threshold `T_*` (Paper 95).
//! Pure `#![no_std]` Zero-Heap arithmetic via `libm`.

/// Universal critical third-derivative ratio `T_* / c = (3 - sqrt(3)) / 6 ≈ 0.2113248654`.
/// Below `T_*`, `f(T) = exp(-c / T)` has positive 1st, 2nd, and 3rd derivatives (`f', f'', f''' > 0`).
pub const T_STAR_RATIO: f64 = 0.211_324_865_405_187_13;

/// Critical threshold `T_* = ((3 - sqrt(3)) / 6) * c` for activation scale `c > 0`.
#[inline]
pub fn critical_temperature_t_star(c_activation: f64) -> f64 {
    let ratio = (3.0 - libm::sqrt(3.0)) / 6.0;
    ratio * c_activation.max(0.0)
}

/// Scalar Arrhenius kernel `exp(-c / T)` guarded cleanly for non-positive temperatures.
#[inline]
pub fn arrhenius_rate(temp: f64, c_activation: f64) -> f64 {
    if temp <= 1e-15 || c_activation < 0.0 {
        0.0
    } else {
        libm::exp(-c_activation / temp)
    }
}

/// Two-sided enclosure of thermal expectation `E[exp(-c / T)]` on `[t_min, t_max]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThermalEnclosure {
    pub jensen_lower: f64,
    pub exact_mean: f64,
    pub chord_upper: f64,
    pub mean_temp: f64,
    pub t_star: f64,
    pub strictly_subcritical: bool,
}

/// Compute two-sided Jensen–Chord enclosure `f(E[T]) <= E[f(T)] <= chord(E[T])` (Theorem 95.1)
/// on `[t_min, t_max] < T_* = ((3 - sqrt(3)) / 6) * c`.
/// Normalizes non-negative weights on the fly with zero heap allocation.
pub fn two_sided_thermal_enclosure(
    temps: &[f64],
    weights: &[f64],
    t_min: f64,
    t_max: f64,
    c_activation: f64,
) -> Option<ThermalEnclosure> {
    let n = temps.len().min(weights.len());
    if n == 0 || t_min <= 0.0 || t_max < t_min || c_activation <= 0.0 {
        return None;
    }
    let mut w_sum = 0.0;
    for &w in &weights[..n] {
        if w < 0.0 || !w.is_finite() {
            return None;
        }
        w_sum += w;
    }
    if w_sum <= 1e-15 {
        return None;
    }

    let t_star = critical_temperature_t_star(c_activation);
    let mut all_in_range = t_max < t_star;
    let mut mean_temp = 0.0;
    let mut exact_mean = 0.0;
    for i in 0..n {
        let t = temps[i];
        let wn = weights[i] / w_sum;
        if t < t_min - 1e-12 || t > t_max + 1e-12 {
            all_in_range = false;
        }
        mean_temp += wn * t;
        exact_mean += wn * arrhenius_rate(t, c_activation);
    }

    let jensen_lower = arrhenius_rate(mean_temp, c_activation);
    let f_lo = arrhenius_rate(t_min, c_activation);
    let f_hi = arrhenius_rate(t_max, c_activation);
    let chord_upper = if t_max - t_min <= 1e-15 {
        f_lo
    } else {
        f_lo + (f_hi - f_lo) * ((mean_temp - t_min) / (t_max - t_min))
    };

    Some(ThermalEnclosure {
        jensen_lower,
        exact_mean,
        chord_upper,
        mean_temp,
        t_star,
        strictly_subcritical: all_in_range,
    })
}

/// Decompose the exact Jensen excess `E[f(T)] - f(E[T])` across dyadic fluctuation octaves
/// `|T_i - T_bar| / T_bar` into `out_octaves` (Bregman divergence attribution; zero-heap).
/// Returns `(total_jensen_excess, bins_written)` where `sum(out_octaves) == exact_mean - f(mean_temp)`.
pub fn octave_jensen_attribution(
    temps: &[f64],
    weights: &[f64],
    c_activation: f64,
    out_octaves: &mut [f64],
) -> (f64, usize) {
    for slot in out_octaves.iter_mut() {
        *slot = 0.0;
    }
    let n = temps.len().min(weights.len());
    if n == 0 || out_octaves.is_empty() || c_activation <= 0.0 {
        return (0.0, 0);
    }
    let mut w_sum = 0.0;
    let mut mean_t = 0.0;
    for i in 0..n {
        let w = weights[i].max(0.0);
        w_sum += w;
        mean_t += w * temps[i];
    }
    if w_sum <= 1e-15 || mean_t <= 1e-15 {
        return (0.0, 0);
    }
    mean_t /= w_sum;

    let f_bar = arrhenius_rate(mean_t, c_activation);
    // f'(T_bar) = (c / T_bar^2) * f(T_bar)
    let df_bar = (c_activation / (mean_t * mean_t)) * f_bar;
    let k_bins = out_octaves.len();
    let mut total_excess = 0.0;

    for i in 0..n {
        let wn = weights[i].max(0.0) / w_sum;
        let t = temps[i];
        let bregman = (arrhenius_rate(t, c_activation) - f_bar) - df_bar * (t - mean_t);
        let rel = libm::fabs(t - mean_t) / mean_t;
        // Map rel in (2^{-(k+1)}, 2^{-k}] -> octave k; extreme outliers -> 0, tiny -> last
        let bin = if rel <= 1e-15 {
            k_bins - 1
        } else {
            let neg_log2 = -libm::log2(rel);
            if neg_log2 <= 0.0 {
                0
            } else {
                (libm::floor(neg_log2) as usize).min(k_bins - 1)
            }
        };
        let contrib = wn * bregman;
        out_octaves[bin] += contrib;
        total_excess += contrib;
    }

    (total_excess, k_bins)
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
    fn test_thm95_two_sided_enclosure_and_octave_conservation() {
        let c = 100.0;
        let t_star = critical_temperature_t_star(c);
        assert!(libm::fabs(t_star / c - T_STAR_RATIO) < 1e-12);

        let t_min = 0.05 * c;
        let t_max = 0.90 * t_star;
        let mut seed = 42u64;
        const N: usize = 64;
        let mut temps = [0.0f64; N];
        let mut weights = [0.0f64; N];
        for i in 0..N {
            temps[i] = t_min + lcg_next(&mut seed) * (t_max - t_min);
            weights[i] = 0.2 + lcg_next(&mut seed);
        }

        let enc = two_sided_thermal_enclosure(&temps, &weights, t_min, t_max, c).unwrap();
        assert!(enc.strictly_subcritical);
        assert!(
            enc.jensen_lower <= enc.exact_mean + 1e-15,
            "Jensen lower bound violated: {} > {}",
            enc.jensen_lower,
            enc.exact_mean
        );
        assert!(
            enc.exact_mean <= enc.chord_upper + 1e-15,
            "Chord upper bound violated: {} > {}",
            enc.exact_mean,
            enc.chord_upper
        );

        let mut bins = [0.0f64; 8];
        let (total_excess, written) = octave_jensen_attribution(&temps, &weights, c, &mut bins);
        assert_eq!(written, 8);
        let bin_sum: f64 = bins.iter().sum();
        let expected_excess = enc.exact_mean - enc.jensen_lower;
        assert!(
            libm::fabs(total_excess - expected_excess) < 1e-12,
            "Bregman conservation failed: {total_excess} vs {expected_excess}"
        );
        assert!(
            libm::fabs(bin_sum - total_excess) < 1e-12,
            "Octave bin sum mismatch: {bin_sum} vs {total_excess}"
        );
        for &b in &bins {
            assert!(b >= -1e-15, "Convexity violated in octave bin: {b}");
        }
    }
}
