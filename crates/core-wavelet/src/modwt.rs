// SPDX-License-Identifier: MIT OR Apache-2.0
//! Shift-Invariant Circular MODWT (Haar / D4 / LA8), Zero-Phase MRA (`D_j`, `S_J`),
//! Cross-Covariance Energy Partition, and Arrhenius Loop Suppression Bound (Paper 120).
//! Pure `#![no_std]` Zero-Heap arithmetic.

use core_ops::CoreOpsError;

use crate::{MultiScaleBank, WaveletFilter};

/// Supported orthonormal DWT filter families for MODWT & MRA.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModwtFamily {
    Haar,
    D4,
    La8,
}

const HAAR_LP: [f64; 2] = [
    core::f64::consts::FRAC_1_SQRT_2,
    core::f64::consts::FRAC_1_SQRT_2,
];
const HAAR_HP: [f64; 2] = [
    core::f64::consts::FRAC_1_SQRT_2,
    -core::f64::consts::FRAC_1_SQRT_2,
];

// Daubechies 4-tap: (1+s3, 3+s3, 3-s3, 1-s3) / (4*sqrt(2))
const D4_LP: [f64; 4] = [
    0.482_962_913_144_534_16,
    0.836_516_303_737_807_9,
    0.224_143_868_042_013_4,
    -0.129_409_522_551_260_37,
];
const D4_HP: [f64; 4] = [
    -0.129_409_522_551_260_37,
    -0.224_143_868_042_013_4,
    0.836_516_303_737_807_9,
    -0.482_962_913_144_534_16,
];

// Least Asymmetric Daubechies 8-tap (LA8 / Symmlet-8)
const LA8_LP: [f64; 8] = [
    -0.075_765_714_789_502_25,
    -0.029_635_527_646_002_59,
    0.497_618_667_632_775,
    0.803_738_751_805_132_2,
    0.297_857_795_605_306_1,
    -0.099_219_543_576_633_48,
    -0.012_603_967_262_031_33,
    0.032_223_100_604_051_47,
];
const LA8_HP: [f64; 8] = [
    0.032_223_100_604_051_47,
    0.012_603_967_262_031_33,
    -0.099_219_543_576_633_48,
    -0.297_857_795_605_306_1,
    0.803_738_751_805_132_2,
    -0.497_618_667_632_775,
    -0.029_635_527_646_002_59,
    0.075_765_714_789_502_25,
];

impl WaveletFilter for ModwtFamily {
    fn name(&self) -> &'static str {
        match self {
            Self::Haar => "Haar",
            Self::D4 => "D4",
            Self::La8 => "LA8",
        }
    }

    fn filter_len(&self) -> usize {
        match self {
            Self::Haar => 2,
            Self::D4 => 4,
            Self::La8 => 8,
        }
    }

    fn lowpass(&self) -> &[f64] {
        match self {
            Self::Haar => &HAAR_LP,
            Self::D4 => &D4_LP,
            Self::La8 => &LA8_LP,
        }
    }

    fn highpass(&self) -> &[f64] {
        match self {
            Self::Haar => &HAAR_HP,
            Self::D4 => &D4_HP,
            Self::La8 => &LA8_HP,
        }
    }
}

/// Multi-scale circular Maximal Overlap Discrete Wavelet Transform (MODWT) bank.
#[derive(Clone, Copy, Debug)]
pub struct ModwtBank {
    pub family: ModwtFamily,
    pub levels: usize,
}

impl MultiScaleBank for ModwtBank {
    fn num_scales(&self) -> usize {
        self.levels
    }

    fn min_scratch_len(&self, signal_len: usize) -> usize {
        2 * signal_len
    }

    fn analyze_scales(
        &self,
        signal: &[f64],
        detail_bands: &mut [&mut [f64]],
        approx_out: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), CoreOpsError> {
        let n = signal.len();
        if n == 0 || self.levels == 0 || detail_bands.len() < self.levels || approx_out.len() != n {
            return Err(CoreOpsError::InvalidDimension);
        }
        if scratch.len() < self.min_scratch_len(n) {
            return Err(CoreOpsError::BufferTooSmall);
        }
        for band in &detail_bands[..self.levels] {
            if band.len() != n {
                return Err(CoreOpsError::InvalidDimension);
            }
        }
        let inv_sqrt2 = core::f64::consts::FRAC_1_SQRT_2;
        let h = self.family.lowpass();
        let g = self.family.highpass();
        let f_len = self.family.filter_len();

        let (v_cur, rest) = scratch.split_at_mut(n);
        let v_next = &mut rest[..n];
        v_cur.copy_from_slice(signal);

        for (j, band) in detail_bands[..self.levels].iter_mut().enumerate() {
            let step = 1usize << j;
            for t in 0..n {
                let mut w_sum = 0.0;
                let mut v_sum = 0.0;
                for l in 0..f_len {
                    let shift = (step * l) % n;
                    let idx = (t + n - shift) % n;
                    let val = v_cur[idx];
                    w_sum += (g[l] * inv_sqrt2) * val;
                    v_sum += (h[l] * inv_sqrt2) * val;
                }
                band[t] = w_sum;
                v_next[t] = v_sum;
            }
            v_cur.copy_from_slice(v_next);
        }
        approx_out.copy_from_slice(v_cur);
        Ok(())
    }
}

impl ModwtBank {
    /// Zero-phase circular MODWT synthesis inverse step from level `lvl_zero_based` `(w_j, v_j)` to `v_{j-1}`.
    fn inverse_step(&self, w_in: &[f64], v_in: &[f64], v_out: &mut [f64], lvl_zero_based: usize) {
        let n = v_out.len();
        let step = 1usize << lvl_zero_based;
        let h = self.family.lowpass();
        let g = self.family.highpass();
        let f_len = self.family.filter_len();
        let inv_sqrt2 = core::f64::consts::FRAC_1_SQRT_2;

        for (t, out_slot) in v_out.iter_mut().enumerate() {
            let mut sum = 0.0;
            for l in 0..f_len {
                let idx = (t + step * l) % n;
                sum += (g[l] * inv_sqrt2) * w_in[idx] + (h[l] * inv_sqrt2) * v_in[idx];
            }
            *out_slot = sum;
        }
    }

    /// Reconstruct full signal from MODWT wavelet bands `w_bands` and final scaling band `v_j`.
    /// Requires `scratch.len() >= 3 * n`.
    pub fn reconstruct(
        &self,
        w_bands: &[&[f64]],
        v_j: &[f64],
        out: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), CoreOpsError> {
        let n = out.len();
        if n == 0 || w_bands.len() < self.levels || v_j.len() != n {
            return Err(CoreOpsError::InvalidDimension);
        }
        if scratch.len() < 3 * n {
            return Err(CoreOpsError::BufferTooSmall);
        }
        let (v_cur, rest) = scratch.split_at_mut(n);
        let (v_prev, _) = rest.split_at_mut(n);
        v_cur.copy_from_slice(v_j);
        for j in (0..self.levels).rev() {
            self.inverse_step(w_bands[j], v_cur, v_prev, j);
            v_cur.copy_from_slice(v_prev);
        }
        out.copy_from_slice(v_cur);
        Ok(())
    }

    /// Zero-Phase Multiresolution Analysis (`D_1..D_J` and `S_J`) such that `sum_j D_j + S_J == signal` identically.
    /// `mra_details` (`[&mut [f64]; levels]`), `mra_smooth`, and `scratch` (`len >= 5 * n`).
    pub fn mra(
        &self,
        signal: &[f64],
        w_bands: &[&[f64]],
        v_j: &[f64],
        mra_details: &mut [&mut [f64]],
        mra_smooth: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), CoreOpsError> {
        let n = signal.len();
        if n == 0
            || w_bands.len() < self.levels
            || mra_details.len() < self.levels
            || v_j.len() != n
            || mra_smooth.len() != n
        {
            return Err(CoreOpsError::InvalidDimension);
        }
        if scratch.len() < 3 * n {
            return Err(CoreOpsError::BufferTooSmall);
        }
        let (zeros, rest) = scratch.split_at_mut(n);
        let (cur, next) = rest.split_at_mut(n);
        for z in zeros.iter_mut() {
            *z = 0.0;
        }

        // Smooth MRA component S_J: propagate v_j only
        cur.copy_from_slice(v_j);
        for k in (0..self.levels).rev() {
            self.inverse_step(zeros, cur, next, k);
            cur.copy_from_slice(next);
        }
        mra_smooth.copy_from_slice(cur);

        // Detail MRA components D_j: inject w_j at level j, then propagate up as pure scaling
        for (j, d_out) in mra_details[..self.levels].iter_mut().enumerate() {
            self.inverse_step(w_bands[j], zeros, cur, j);
            for k in (0..j).rev() {
                self.inverse_step(zeros, cur, next, k);
                cur.copy_from_slice(next);
            }
            d_out.copy_from_slice(cur);
        }
        Ok(())
    }
}

/// Wavelet cross-covariance contribution `(1 / N) * sum_t W_{X,t} * W_{Y,t}` at one MODWT band.
#[inline]
pub fn modwt_band_cross_cov(band_x: &[f64], band_y: &[f64]) -> f64 {
    let n = band_x.len().min(band_y.len());
    if n == 0 {
        return 0.0;
    }
    let mut acc = 0.0;
    for i in 0..n {
        acc += band_x[i] * band_y[i];
    }
    acc / (n as f64)
}

/// Paper 120 Arrhenius hysteresis loop-suppression bound: partitions high-frequency oscillatory
/// cross-covariance (`j < j_cutoff`, where rapid hysteresis loops occur) from slow quasi-static
/// thermal transport (`j >= j_cutoff`).
/// Returns `(retained_slow_cov, suppressed_loop_amplitude_bound)`.
#[inline]
pub fn arrhenius_loop_suppression_bound(
    band_cross_covs: &[f64],
    j_cutoff: usize,
    sensitivity_gain: f64,
) -> (f64, f64) {
    let gain = libm::fabs(sensitivity_gain);
    let mut retained = 0.0;
    let mut suppressed = 0.0;
    for (j, &c) in band_cross_covs.iter().enumerate() {
        if j < j_cutoff {
            suppressed += gain * libm::fabs(c);
        } else {
            retained += c;
        }
    }
    (retained, suppressed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lcg_next;

    #[test]
    fn test_modwt_haar_d4_la8_exact_mra_and_cross_covariance_partition() {
        const N: usize = 64;
        const J: usize = 4;
        let mut seed = 42u64;
        let mut x = [0.0f64; N];
        let mut y = [0.0f64; N];
        for i in 0..N {
            let t = (i as f64) / (N as f64);
            x[i] = 2.0 * libm::sin(2.0 * core::f64::consts::PI * 3.0 * t)
                + 0.7 * libm::cos(2.0 * core::f64::consts::PI * 11.0 * t)
                + 0.4 * (lcg_next(&mut seed) - 0.5);
            y[i] = 1.5 * libm::sin(2.0 * core::f64::consts::PI * 3.0 * t + 0.3)
                - 0.5 * libm::cos(2.0 * core::f64::consts::PI * 11.0 * t)
                + 0.3 * (lcg_next(&mut seed) - 0.5);
        }

        // Verify orthonormal QMF filter axioms for all 3 families first
        for fam in [ModwtFamily::Haar, ModwtFamily::D4, ModwtFamily::La8] {
            let h = fam.lowpass();
            let g = fam.highpass();
            let l = fam.filter_len();
            let sum_h: f64 = h.iter().sum();
            let norm_h: f64 = h.iter().map(|&v| v * v).sum();
            let sum_g: f64 = g.iter().sum();
            assert!(libm::fabs(sum_h - core::f64::consts::SQRT_2) < 1e-12);
            assert!(libm::fabs(norm_h - 1.0) < 1e-12);
            assert!(libm::fabs(sum_g) < 1e-12);
            // Even shifts orthogonality
            for m in 1..(l / 2) {
                let mut dot = 0.0;
                for i in 0..(l - 2 * m) {
                    dot += h[i] * h[i + 2 * m];
                }
                assert!(
                    libm::fabs(dot) < 1e-12,
                    "Non-orthogonal {fam:?} m={m}: {dot}"
                );
            }

            let bank = ModwtBank {
                family: fam,
                levels: J,
            };
            let mut scratch = [0.0f64; 3 * N];

            let mut wx0 = [0.0f64; N];
            let mut wx1 = [0.0f64; N];
            let mut wx2 = [0.0f64; N];
            let mut wx3 = [0.0f64; N];
            let mut vx = [0.0f64; N];
            {
                let mut w_mut: [&mut [f64]; J] = [&mut wx0, &mut wx1, &mut wx2, &mut wx3];
                bank.analyze_scales(&x, &mut w_mut, &mut vx, &mut scratch)
                    .unwrap();
            }

            let mut wy0 = [0.0f64; N];
            let mut wy1 = [0.0f64; N];
            let mut wy2 = [0.0f64; N];
            let mut wy3 = [0.0f64; N];
            let mut vy = [0.0f64; N];
            {
                let mut wy_mut: [&mut [f64]; J] = [&mut wy0, &mut wy1, &mut wy2, &mut wy3];
                bank.analyze_scales(&y, &mut wy_mut, &mut vy, &mut scratch)
                    .unwrap();
            }

            // 1) Reconstruction & MRA sum == x to < 1e-12
            let wx_refs: [&[f64]; J] = [&wx0, &wx1, &wx2, &wx3];
            let mut recon = [0.0f64; N];
            bank.reconstruct(&wx_refs, &vx, &mut recon, &mut scratch)
                .unwrap();
            for i in 0..N {
                assert!(
                    libm::fabs(recon[i] - x[i]) < 1e-12,
                    "{fam:?} MODWT reconstruct error at {i}"
                );
            }

            let mut d0 = [0.0f64; N];
            let mut d1 = [0.0f64; N];
            let mut d2 = [0.0f64; N];
            let mut d3 = [0.0f64; N];
            let mut sj = [0.0f64; N];
            {
                let mut d_mut: [&mut [f64]; J] = [&mut d0, &mut d1, &mut d2, &mut d3];
                bank.mra(&x, &wx_refs, &vx, &mut d_mut, &mut sj, &mut scratch)
                    .unwrap();
            }
            for i in 0..N {
                let sum_mra = d0[i] + d1[i] + d2[i] + d3[i] + sj[i];
                assert!(
                    libm::fabs(sum_mra - x[i]) < 1e-12,
                    "{fam:?} MRA sum error at {i}: {sum_mra} vs {}",
                    x[i]
                );
            }

            // 2) Exact Parseval cross-covariance energy partition
            let total_xy = modwt_band_cross_cov(&x, &y);
            let cov_bands = [
                modwt_band_cross_cov(&wx0, &wy0),
                modwt_band_cross_cov(&wx1, &wy1),
                modwt_band_cross_cov(&wx2, &wy2),
                modwt_band_cross_cov(&wx3, &wy3),
            ];
            let cov_vj = modwt_band_cross_cov(&vx, &vy);
            let part_sum: f64 = cov_bands.iter().sum::<f64>() + cov_vj;
            assert!(
                libm::fabs(part_sum - total_xy) < 1e-12,
                "{fam:?} cross-covariance partition failed: {part_sum} vs {total_xy}"
            );

            // Shift invariance verification: circular shift of input by 3 samples produces equal total band variance
            let mut x_shift = [0.0f64; N];
            for i in 0..N {
                x_shift[i] = x[(i + 3) % N];
            }
            let mut ws0 = [0.0f64; N];
            let mut ws1 = [0.0f64; N];
            let mut ws2 = [0.0f64; N];
            let mut ws3 = [0.0f64; N];
            let mut vs = [0.0f64; N];
            {
                let mut ws_mut: [&mut [f64]; J] = [&mut ws0, &mut ws1, &mut ws2, &mut ws3];
                bank.analyze_scales(&x_shift, &mut ws_mut, &mut vs, &mut scratch)
                    .unwrap();
            }
            assert!(
                libm::fabs(modwt_band_cross_cov(&wx0, &wx0) - modwt_band_cross_cov(&ws0, &ws0))
                    < 1e-12
            );

            let (ret, sup) = arrhenius_loop_suppression_bound(&cov_bands, 2, 1.5);
            assert!(ret.is_finite() && sup >= 0.0);
        }
    }
}
