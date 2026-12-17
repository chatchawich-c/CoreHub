// SPDX-License-Identifier: MIT OR Apache-2.0
//! Nonlinear High-Breakdown Lifting Schemes: `MedianLifting` (2m+1, 50% breakdown),
//! `Median3Update`, and `TheilSenLifting` (2 vanishing moments, 29.29% breakdown) (Paper 117).
//! Pure `#![no_std]` Zero-Heap arithmetic reusing `core_nonparam::theil_sen`.

use core_nonparam::theil_sen::{fast_theil_sen_slice, median_in_place};
use core_ops::CoreOpsError;

use crate::LiftingScheme;

/// Standalone 3-point median update helper (`Median3Update`) preventing isolated gross spikes
/// in detail coefficients `d` from leaking into coarse scale approximation `s`.
#[inline]
pub fn median3(a: f64, b: f64, c: f64) -> f64 {
    if a <= b {
        if b <= c {
            b
        } else if a <= c {
            c
        } else {
            a
        }
    } else if a <= c {
        a
    } else if b <= c {
        c
    } else {
        b
    }
}

/// Nonlinear `MedianLifting` using a `2 * half_width + 1` local median prediction window on even samples
/// and optional `Median3Update` (50% breakdown point, zero step ringing, exactly invertible).
#[derive(Clone, Copy, Debug)]
pub struct MedianLifting {
    pub half_width: usize,
    pub use_median3_update: bool,
}

impl Default for MedianLifting {
    fn default() -> Self {
        Self {
            half_width: 2,
            use_median3_update: true,
        }
    }
}

impl MedianLifting {
    fn predict_at(&self, s: &[f64], k: usize, win_buf: &mut [f64]) -> f64 {
        let n_s = s.len();
        let w = (2 * self.half_width + 1).min(win_buf.len());
        let start = k.saturating_sub(self.half_width);
        let mut count = 0usize;
        for offset in 0..w {
            let idx = (start + offset).min(n_s - 1);
            win_buf[count] = s[idx];
            count += 1;
        }
        median_in_place(&mut win_buf[..count])
    }

    fn update_delta(use_med3: bool, d: &[f64], k: usize) -> f64 {
        if !use_med3 || d.is_empty() {
            return 0.0;
        }
        let d_prev = if k > 0 { d[k - 1] } else { d[0] };
        let d_cur = if k < d.len() { d[k] } else { d[d.len() - 1] };
        let d_next = if k + 1 < d.len() { d[k + 1] } else { d_cur };
        0.5 * median3(d_prev, d_cur, d_next)
    }
}

impl LiftingScheme<f64> for MedianLifting {
    /// Forward transform requiring `scratch.len() >= signal.len() + 2 * self.half_width + 1`.
    fn forward_in_place(
        &self,
        signal: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<usize, CoreOpsError> {
        let n = signal.len();
        if n < 2 {
            return Ok(n);
        }
        let w = 2 * self.half_width + 1;
        if scratch.len() < n + w {
            return Err(CoreOpsError::BufferTooSmall);
        }
        let n_s = n.div_ceil(2);
        let n_d = n / 2;
        let (work, win_buf) = scratch.split_at_mut(n);
        let (s, d) = work.split_at_mut(n_s);
        for i in 0..n_s {
            s[i] = signal[2 * i];
        }
        for i in 0..n_d {
            d[i] = signal[2 * i + 1];
        }
        for (k, dk) in d.iter_mut().enumerate() {
            *dk -= self.predict_at(s, k, win_buf);
        }
        if self.use_median3_update {
            for (k, sk) in s.iter_mut().enumerate() {
                *sk += Self::update_delta(true, d, k);
            }
        }
        signal.copy_from_slice(work);
        Ok(n_s)
    }

    /// Exact lossless inverse transform requiring `scratch.len() >= coeffs.len() + 2 * self.half_width + 1`.
    fn inverse_in_place(
        &self,
        coeffs: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<usize, CoreOpsError> {
        let n = coeffs.len();
        if n < 2 {
            return Ok(n);
        }
        let w = 2 * self.half_width + 1;
        if scratch.len() < n + w {
            return Err(CoreOpsError::BufferTooSmall);
        }
        let n_s = n.div_ceil(2);
        let n_d = n / 2;
        let (work, win_buf) = scratch.split_at_mut(n);
        work.copy_from_slice(coeffs);
        let (s, d) = work.split_at_mut(n_s);
        if self.use_median3_update {
            for (k, sk) in s.iter_mut().enumerate() {
                *sk -= Self::update_delta(true, d, k);
            }
        }
        for (k, dk) in d.iter_mut().enumerate() {
            *dk += self.predict_at(s, k, win_buf);
        }
        for i in 0..n_s {
            coeffs[2 * i] = s[i];
        }
        for i in 0..n_d {
            coeffs[2 * i + 1] = d[i];
        }
        Ok(n)
    }
}

/// High-breakdown `TheilSenLifting` predicting odd samples from local robust linear fits
/// over `(2 * half_width + 1)` even neighbors via `core_nonparam::theil_sen::fast_theil_sen_slice`
/// (2 vanishing moments: annihilates constants & linear ramps; 29.29% outlier breakdown).
#[derive(Clone, Copy, Debug)]
pub struct TheilSenLifting {
    pub half_width: usize,
    pub use_median3_update: bool,
}

impl Default for TheilSenLifting {
    fn default() -> Self {
        Self {
            half_width: 3, // window size 7 (up to ~2 outliers per window < 29.29%)
            use_median3_update: true,
        }
    }
}

impl TheilSenLifting {
    fn predict_linear_at(&self, s: &[f64], k: usize, scratch: &mut [f64]) -> f64 {
        let n_s = s.len();
        let w = (2 * self.half_width + 1).min(n_s);
        if w < 2 {
            return s[k.min(n_s - 1)];
        }
        let max_start = n_s - w;
        let start = k.saturating_sub(self.half_width).min(max_start);
        let (t_win, rest) = scratch.split_at_mut(w);
        let (s_win, ts_scratch) = rest.split_at_mut(w);
        for i in 0..w {
            let idx = start + i;
            t_win[i] = idx as f64;
            s_win[i] = s[idx];
        }
        let (slope, intercept) = fast_theil_sen_slice(t_win, s_win, ts_scratch);
        slope * (k as f64 + 0.5) + intercept
    }

    /// Required scratch length `>= n + w * (w + 3)` where `w = 2 * half_width + 1`.
    #[inline]
    pub fn min_scratch_len(&self, n: usize) -> usize {
        let w = 2 * self.half_width + 1;
        n + w * (w + 3)
    }
}

impl LiftingScheme<f64> for TheilSenLifting {
    fn forward_in_place(
        &self,
        signal: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<usize, CoreOpsError> {
        let n = signal.len();
        if n < 2 {
            return Ok(n);
        }
        if scratch.len() < self.min_scratch_len(n) {
            return Err(CoreOpsError::BufferTooSmall);
        }
        let n_s = n.div_ceil(2);
        let n_d = n / 2;
        let (work, pred_scratch) = scratch.split_at_mut(n);
        let (s, d) = work.split_at_mut(n_s);
        for i in 0..n_s {
            s[i] = signal[2 * i];
        }
        for i in 0..n_d {
            d[i] = signal[2 * i + 1];
        }
        for (k, dk) in d.iter_mut().enumerate() {
            *dk -= self.predict_linear_at(s, k, pred_scratch);
        }
        if self.use_median3_update {
            for (k, sk) in s.iter_mut().enumerate() {
                *sk += MedianLifting::update_delta(true, d, k);
            }
        }
        signal.copy_from_slice(work);
        Ok(n_s)
    }

    fn inverse_in_place(
        &self,
        coeffs: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<usize, CoreOpsError> {
        let n = coeffs.len();
        if n < 2 {
            return Ok(n);
        }
        if scratch.len() < self.min_scratch_len(n) {
            return Err(CoreOpsError::BufferTooSmall);
        }
        let n_s = n.div_ceil(2);
        let n_d = n / 2;
        let (work, pred_scratch) = scratch.split_at_mut(n);
        work.copy_from_slice(coeffs);
        let (s, d) = work.split_at_mut(n_s);
        if self.use_median3_update {
            for (k, sk) in s.iter_mut().enumerate() {
                *sk -= MedianLifting::update_delta(true, d, k);
            }
        }
        for (k, dk) in d.iter_mut().enumerate() {
            *dk += self.predict_linear_at(s, k, pred_scratch);
        }
        for i in 0..n_s {
            coeffs[2 * i] = s[i];
        }
        for i in 0..n_d {
            coeffs[2 * i + 1] = d[i];
        }
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_median_lifting_50pct_spikes_zero_ringing_and_theilsen_linear_ramp() {
        // 1) Zero ringing on step function + exact inverse under +-1e12 spikes + 50% breakdown
        let med = MedianLifting {
            half_width: 2,
            use_median3_update: true,
        };
        const N: usize = 64;
        let mut step = [0.0f64; N];
        for (i, slot) in step.iter_mut().enumerate() {
            *slot = if i < 32 { 0.0 } else { 10.0 };
        }
        let mut work = step;
        let mut scratch = [0.0f64; N + 16];
        let n_s = med.forward_in_place(&mut work, &mut scratch).unwrap();
        // Zero ringing strictly away from transition edge k = 15..16
        for (k, &dk) in work[n_s..].iter().enumerate() {
            if !(14..=17).contains(&k) {
                assert!(
                    libm::fabs(dk) < 1e-12,
                    "Step ringing detected at k={k}: {dk}"
                );
            }
        }
        med.inverse_in_place(&mut work, &mut scratch).unwrap();
        for i in 0..N {
            assert!(libm::fabs(work[i] - step[i]) < 1e-12);
        }

        // Inject 50%-tolerated spikes (+-1e12) into 2 out of 5 samples in a window around k=6
        let mut spiked = [5.0f64; N];
        spiked[2 * 5] = 1e12;
        spiked[2 * 7] = -1e12;
        let orig_spiked = spiked;
        let n_s2 = med.forward_in_place(&mut spiked, &mut scratch).unwrap();
        // Prediction for odd sample 2*6+1 uses even window {k=4,5,6,7,8} = {5, 1e12, 5, -1e12, 5}
        // Median is 5.0 -> detail at k=6 is 0.0 despite +-1e12 neighbors!
        assert!(
            libm::fabs(spiked[n_s2 + 6]) < 1e-12,
            "Median5 failed to reject +-1e12 spikes: {}",
            spiked[n_s2 + 6]
        );
        // Coarse s[6] also protected from spike detail leakage via Median3Update
        assert!(libm::fabs(spiked[6] - 5.0) < 1e-12);
        med.inverse_in_place(&mut spiked, &mut scratch).unwrap();
        for i in 0..N {
            assert!(libm::fabs(spiked[i] - orig_spiked[i]) <= 1e-3);
        }

        // 2) TheilSenLifting: 2 vanishing moments on linear ramp + resilience under 25% corruption
        let ts = TheilSenLifting {
            half_width: 4, // w = 9 -> 2/9 = 22.2% < 29.29%; test 2 spikes in 9 = 22.2% & periodic 1/4 in signal = 25%
            use_median3_update: true,
        };
        let mut ramp = [0.0f64; N];
        for (i, slot) in ramp.iter_mut().enumerate() {
            *slot = 2.5 * (i as f64) - 7.0;
        }
        let mut ramp_out = ramp;
        let mut ts_scratch = [0.0f64; N + 256];
        let n_s3 = ts.forward_in_place(&mut ramp_out, &mut ts_scratch).unwrap();
        for &dk in &ramp_out[n_s3..] {
            assert!(
                libm::fabs(dk) < 1e-10,
                "Linear ramp not annihilated (2 vanishing moments): {dk}"
            );
        }
        ts.inverse_in_place(&mut ramp_out, &mut ts_scratch).unwrap();
        for i in 0..N {
            assert!(libm::fabs(ramp_out[i] - ramp[i]) < 1e-10);
        }

        // 25% gross outlier corruption on even grid (every 4th even sample -> 2 of 8 = 25%)
        let mut corrupt = ramp;
        let mut ev = 0usize;
        while ev < n_s3 {
            if ev.is_multiple_of(4) {
                corrupt[2 * ev] += 1_000_000.0;
            }
            ev += 1;
        }
        let orig_corrupt = corrupt;
        ts.forward_in_place(&mut corrupt, &mut ts_scratch).unwrap();
        // Clean interior detail k = 10 should still be near 0 because 25% < 29.29% breakdown
        assert!(
            libm::fabs(corrupt[n_s3 + 10]) < 1e-8,
            "TheilSenLifting broke under 25% corruption: {}",
            corrupt[n_s3 + 10]
        );
        ts.inverse_in_place(&mut corrupt, &mut ts_scratch).unwrap();
        for i in 0..N {
            assert!(libm::fabs(corrupt[i] - orig_corrupt[i]) < 1e-6);
        }
    }
}
