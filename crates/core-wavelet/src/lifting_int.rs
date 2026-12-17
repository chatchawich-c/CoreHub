// SPDX-License-Identifier: MIT OR Apache-2.0
//! Integer-to-Integer Reversible CDF 5/3 Lifting (`>> 1`, `>> 2`), Dynamic-Range Overflow Bound,
//! and Lossy Haar Arrhenius Underestimation Bounds (Paper 116).
//! Pure `#![no_std]` Zero-Heap arithmetic.

use core_nonparam::thermal_logq::arrhenius_rate;
use core_ops::CoreOpsError;

use crate::LiftingScheme;

/// Integer CDF 5/3 (LeGall 5/3) reversible integer lifting wavelet transform.
#[derive(Clone, Copy, Debug, Default)]
pub struct Cdf53Int;

/// Conservative worst-case magnitude bound after `levels` stages of CDF 5/3 lifting
/// given bounded inputs `|x[i]| <= b_max`: `max |s^(J)|, |d^(J)| <= 2^J * B`.
#[inline]
pub fn overflow_bound(b_max: i64, levels: u32) -> i64 {
    let b_abs = b_max.saturating_abs();
    let gain = 1i64.checked_shl(levels).unwrap_or(i64::MAX);
    b_abs.saturating_mul(gain)
}

/// Lossy Haar averaging underestimation bounds for convex sub-critical Arrhenius responses
/// `f(T) = exp(-c / T)` when coarse Haar projection discards detail fluctuations of RMS `sigma_detail`.
/// Valid when `t_min > 0` and `t_max < T_* = ((3 - sqrt(3))/6) * c_activation`:
/// returns `(jensen_curvature_lower, chord_secant_upper)` bounding `E[f(T)] - f(T_mean) >= 0`.
pub fn lossy_haar_arrhenius_underestimation_bounds(
    temp_mean: f64,
    sigma_detail: f64,
    t_min: f64,
    t_max: f64,
    c_activation: f64,
) -> Result<(f64, f64), CoreOpsError> {
    if temp_mean <= 0.0
        || t_min <= 0.0
        || t_max < t_min
        || c_activation <= 0.0
        || sigma_detail < 0.0
    {
        return Err(CoreOpsError::InvalidConfig);
    }
    let f_mean = arrhenius_rate(temp_mean, c_activation);
    // Second derivative f''(T) = c * (c - 2T) / T^4 * exp(-c/T) (strictly positive on (0, c/2))
    let f_second_at_t = |t: f64| {
        if t <= 1e-15 {
            0.0
        } else {
            let t2 = t * t;
            (c_activation * (c_activation - 2.0 * t) / (t2 * t2)) * arrhenius_rate(t, c_activation)
        }
    };
    let lower_second_deriv = f_second_at_t(t_min).max(0.0);
    // Haar detail energy sum (d_{j,k}^2 / 2) equals neglected variance sigma_detail^2
    let lower_underest = 0.5 * lower_second_deriv * sigma_detail * sigma_detail;

    let f_lo = arrhenius_rate(t_min, c_activation);
    let f_hi = arrhenius_rate(t_max, c_activation);
    let secant = if t_max - t_min <= 1e-15 {
        f_lo
    } else {
        f_lo + (f_hi - f_lo) * ((temp_mean - t_min) / (t_max - t_min))
    };
    let upper_underest = (secant - f_mean).max(lower_underest);
    Ok((lower_underest, upper_underest))
}

macro_rules! impl_cdf53_int {
    ($fn_fwd:ident, $fn_inv:ident, $ty:ty) => {
        fn $fn_fwd(data: &mut [$ty], scratch: &mut [$ty]) -> Result<usize, CoreOpsError> {
            let n = data.len();
            if n < 2 {
                return Ok(n);
            }
            if scratch.len() < n {
                return Err(CoreOpsError::BufferTooSmall);
            }
            let n_s = n.div_ceil(2);
            let n_d = n / 2;
            {
                let (s, d) = scratch[..n].split_at_mut(n_s);
                for i in 0..n_s {
                    s[i] = data[2 * i];
                }
                for i in 0..n_d {
                    d[i] = data[2 * i + 1];
                }
                // Predict step (>> 1)
                for k in 0..n_d {
                    let s_l = s[k];
                    let s_r = if k + 1 < n_s { s[k + 1] } else { s[k] };
                    d[k] = d[k].wrapping_sub(s_l.wrapping_add(s_r) >> 1);
                }
                // Update step (>> 2)
                for k in 0..n_s {
                    let d_l = if k > 0 { d[k - 1] } else { d[0] };
                    let d_r = if k < n_d { d[k] } else { d[n_d - 1] };
                    s[k] = s[k].wrapping_add(d_l.wrapping_add(d_r).wrapping_add(2) >> 2);
                }
            }
            data.copy_from_slice(&scratch[..n]);
            Ok(n_s)
        }

        fn $fn_inv(data: &mut [$ty], scratch: &mut [$ty]) -> Result<usize, CoreOpsError> {
            let n = data.len();
            if n < 2 {
                return Ok(n);
            }
            if scratch.len() < n {
                return Err(CoreOpsError::BufferTooSmall);
            }
            let n_s = n.div_ceil(2);
            let n_d = n / 2;
            scratch[..n].copy_from_slice(data);
            let (s, d) = scratch[..n].split_at_mut(n_s);
            // Undo update (>> 2)
            for k in 0..n_s {
                let d_l = if k > 0 { d[k - 1] } else { d[0] };
                let d_r = if k < n_d { d[k] } else { d[n_d - 1] };
                s[k] = s[k].wrapping_sub(d_l.wrapping_add(d_r).wrapping_add(2) >> 2);
            }
            // Undo predict (>> 1)
            for k in 0..n_d {
                let s_l = s[k];
                let s_r = if k + 1 < n_s { s[k + 1] } else { s[k] };
                d[k] = d[k].wrapping_add(s_l.wrapping_add(s_r) >> 1);
            }
            for i in 0..n_s {
                data[2 * i] = s[i];
            }
            for i in 0..n_d {
                data[2 * i + 1] = d[i];
            }
            Ok(n)
        }
    };
}

impl_cdf53_int!(cdf53_fwd_i32, cdf53_inv_i32, i32);
impl_cdf53_int!(cdf53_fwd_i64, cdf53_inv_i64, i64);

impl LiftingScheme<i32> for Cdf53Int {
    fn forward_in_place(
        &self,
        signal: &mut [i32],
        scratch: &mut [i32],
    ) -> Result<usize, CoreOpsError> {
        cdf53_fwd_i32(signal, scratch)
    }

    fn inverse_in_place(
        &self,
        coeffs: &mut [i32],
        scratch: &mut [i32],
    ) -> Result<usize, CoreOpsError> {
        cdf53_inv_i32(coeffs, scratch)
    }
}

impl LiftingScheme<i64> for Cdf53Int {
    fn forward_in_place(
        &self,
        signal: &mut [i64],
        scratch: &mut [i64],
    ) -> Result<usize, CoreOpsError> {
        cdf53_fwd_i64(signal, scratch)
    }

    fn inverse_in_place(
        &self,
        coeffs: &mut [i64],
        scratch: &mut [i64],
    ) -> Result<usize, CoreOpsError> {
        cdf53_inv_i64(coeffs, scratch)
    }
}

impl Cdf53Int {
    /// Multi-level in-place forward transform for `i32` producing packed `[s^(J) | d^(J) | ... | d^(1)]`.
    pub fn forward_levels_i32(
        &self,
        signal: &mut [i32],
        levels: u32,
        scratch: &mut [i32],
    ) -> Result<usize, CoreOpsError> {
        let mut len = signal.len();
        for _ in 0..levels {
            if len < 2 {
                break;
            }
            len = self.forward_in_place(&mut signal[..len], scratch)?;
        }
        Ok(len)
    }

    /// Multi-level in-place inverse transform for `i32`.
    pub fn inverse_levels_i32(
        &self,
        coeffs: &mut [i32],
        levels: u32,
        scratch: &mut [i32],
    ) -> Result<(), CoreOpsError> {
        let n = coeffs.len();
        let mut lengths = [0usize; 32];
        let mut count = 0usize;
        let mut cur = n;
        for _ in 0..levels {
            if cur < 2 || count >= lengths.len() {
                break;
            }
            lengths[count] = cur;
            count += 1;
            cur = cur.div_ceil(2);
        }
        for lvl in (0..count).rev() {
            let len = lengths[lvl];
            self.inverse_in_place(&mut coeffs[..len], scratch)?;
        }
        Ok(())
    }

    /// Multi-level in-place forward transform for `i64`.
    pub fn forward_levels_i64(
        &self,
        signal: &mut [i64],
        levels: u32,
        scratch: &mut [i64],
    ) -> Result<usize, CoreOpsError> {
        let mut len = signal.len();
        for _ in 0..levels {
            if len < 2 {
                break;
            }
            len = self.forward_in_place(&mut signal[..len], scratch)?;
        }
        Ok(len)
    }

    /// Multi-level in-place inverse transform for `i64`.
    pub fn inverse_levels_i64(
        &self,
        coeffs: &mut [i64],
        levels: u32,
        scratch: &mut [i64],
    ) -> Result<(), CoreOpsError> {
        let n = coeffs.len();
        let mut lengths = [0usize; 32];
        let mut count = 0usize;
        let mut cur = n;
        for _ in 0..levels {
            if cur < 2 || count >= lengths.len() {
                break;
            }
            lengths[count] = cur;
            count += 1;
            cur = cur.div_ceil(2);
        }
        for lvl in (0..count).rev() {
            let len = lengths[lvl];
            self.inverse_in_place(&mut coeffs[..len], scratch)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lcg_next;

    #[test]
    fn test_cdf53_zero_bit_lossless_16bit_adc_and_overflow_bound() {
        let lift = Cdf53Int;
        const N: usize = 128;
        const B_ADC: i32 = 32767;
        let mut seed = 42u64;
        let mut orig = [0i32; N];
        for (i, slot) in orig.iter_mut().enumerate() {
            // Mix extreme rail ADC jumps and sinusoidal oscillation inside [-32767, 32767]
            *slot = if i % 16 == 0 {
                B_ADC
            } else if i % 16 == 8 {
                -B_ADC
            } else {
                ((lcg_next(&mut seed) * 2.0 - 1.0) * (B_ADC as f64)) as i32
            };
        }

        let mut buf = orig;
        let mut scratch = [0i32; N];
        let levels = 4u32;
        lift.forward_levels_i32(&mut buf, levels, &mut scratch)
            .unwrap();

        let bound = overflow_bound(B_ADC as i64, levels);
        for &c in &buf {
            assert!(
                (c as i64).abs() <= bound,
                "Coefficient {c} exceeded 2^J * B = {bound}"
            );
        }

        lift.inverse_levels_i32(&mut buf, levels, &mut scratch)
            .unwrap();
        assert_eq!(buf, orig, "CDF 5/3 integer lifting must be 0-bit lossless");

        // Also test i64 and non-power-of-two odd length + Arrhenius lossy underestimation bounds
        const N64: usize = 45;
        let mut orig64 = [0i64; N64];
        for (i, slot) in orig64.iter_mut().enumerate() {
            *slot = ((lcg_next(&mut seed) - 0.5) * 100_000.0) as i64;
            if i % 9 == 0 {
                *slot = -32768;
            }
        }
        let mut buf64 = orig64;
        let mut scratch64 = [0i64; N64];
        lift.forward_levels_i64(&mut buf64, 3, &mut scratch64)
            .unwrap();
        let b64 = overflow_bound(orig64.iter().map(|v| v.abs()).max().unwrap(), 3);
        assert!(buf64.iter().all(|&v| v.abs() <= b64));
        lift.inverse_levels_i64(&mut buf64, 3, &mut scratch64)
            .unwrap();
        assert_eq!(buf64, orig64);

        // Lossy Haar underestimation on sub-critical thermal signal [12.0, 18.0] with c = 100.0
        let t_lo = 12.0;
        let t_hi = 18.0;
        let c_act = 100.0;
        let mut temps = [0.0f64; 32];
        for (i, slot) in temps.iter_mut().enumerate() {
            *slot = if i % 2 == 0 { t_lo } else { t_hi };
        }
        let t_mean = 0.5 * (t_lo + t_hi);
        let sigma_d = 0.5 * (t_hi - t_lo);
        let true_underest = 0.5 * (arrhenius_rate(t_lo, c_act) + arrhenius_rate(t_hi, c_act))
            - arrhenius_rate(t_mean, c_act);
        let (lo, hi) =
            lossy_haar_arrhenius_underestimation_bounds(t_mean, sigma_d, t_lo, t_hi, c_act)
                .unwrap();
        assert!(lo > 0.0 && lo <= true_underest + 1e-12);
        assert!(true_underest <= hi + 1e-12);
    }
}
