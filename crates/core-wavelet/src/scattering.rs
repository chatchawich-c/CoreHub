// SPDX-License-Identifier: MIT OR Apache-2.0
//! 2nd-Order Analytic Morlet Wavelet Scattering (`S^(0..2)`) (Paper 113).
//! Pure `#![no_std]` Zero-Heap Littlewood–Paley Parseval filterbank via `fft_radix2_in_place`.

use core_ops::CoreOpsError;

use crate::fft_radix2_in_place;

/// Configuration for 2nd-order 1D Analytic Morlet Wavelet Scattering transform.
#[derive(Clone, Copy, Debug)]
pub struct WaveletScattering {
    pub num_scales: usize,
    pub q_per_octave: usize,
    pub xi0: f64,
    pub sigma0: f64,
}

impl Default for WaveletScattering {
    fn default() -> Self {
        Self {
            num_scales: 5,
            q_per_octave: 1,
            xi0: 0.75 * core::f64::consts::PI,
            sigma0: 0.25 * core::f64::consts::PI,
        }
    }
}

/// Summary of 2nd-order scattering layer energies `S^(0)`, `S^(1)`, `S^(2)` and total conserved energy.
#[derive(Clone, Copy, Debug)]
pub struct ScatteringOutput {
    pub input_energy: f64,
    pub s0_energy: f64,
    pub s1_energy: f64,
    pub s2_energy: f64,
    pub u2_residual_energy: f64,
    pub total_conserved_energy: f64,
}

impl WaveletScattering {
    /// Required minimum `scratch` length for a signal of power-of-2 length `n`: `12 * n`.
    #[inline]
    pub fn min_scratch_len(&self, n: usize) -> usize {
        12 * n
    }

    /// Evaluate unnormalized Littlewood-Paley weights `(phi_sq, sum_psi_sq_half)` at positive DFT bin `k`
    /// (`0 <= k <= n/2`) so Parseval normalization is exact to machine precision.
    fn raw_weights(&self, k: usize, n: usize) -> (f64, f64) {
        let nf = n as f64;
        let omega = 2.0 * core::f64::consts::PI * (k as f64) / nf;
        let last_scale =
            self.num_scales.saturating_sub(1) as f64 / (self.q_per_octave.max(1) as f64);
        let sigma_phi = self.sigma0 * libm::pow(2.0, -last_scale);
        let phi_raw = libm::exp(-0.5 * (omega / sigma_phi) * (omega / sigma_phi));

        let mut psi_sum = 0.0;
        if k > 0 {
            let mut j = 0usize;
            while j < self.num_scales {
                let scale = libm::pow(2.0, (j as f64) / (self.q_per_octave.max(1) as f64));
                let xi_j = self.xi0 / scale;
                let sig_j = self.sigma0 / scale;
                let psi = self.raw_morlet_at(omega, xi_j, sig_j);
                psi_sum += 0.5 * psi * psi;
                j += 1;
            }
        }
        (phi_raw, psi_sum)
    }

    #[inline]
    fn raw_morlet_at(&self, omega: f64, xi_j: f64, sig_j: f64) -> f64 {
        if omega <= 0.0 {
            return 0.0;
        }
        let d1 = (omega - xi_j) / sig_j;
        let d0 = omega / sig_j;
        let c = libm::exp(-0.5 * (xi_j / sig_j) * (xi_j / sig_j));
        (libm::exp(-0.5 * d1 * d1) - c * libm::exp(-0.5 * d0 * d0)).max(0.0)
    }

    /// Fill Parseval-normalized lowpass spectrum `phi_hat` (length `n`) and scale-`j` analytic
    /// bandpass `psi_hat` (length `n`, nonzero on `1..=n/2`) such that for any real input `x`:
    /// `||x * phi||^2 + sum_j ||x * psi_j||^2 == ||x||^2` identically.
    fn eval_filter_at(&self, k: usize, n: usize, scale_idx: Option<usize>) -> f64 {
        if k > n / 2 {
            // Negative frequencies mirror symmetric phi; analytic psi is strictly 0 for k > n/2
            return match scale_idx {
                None => self.eval_filter_at(n - k, n, None),
                Some(_) => 0.0,
            };
        }
        let (phi_raw, psi_half_sum) = self.raw_weights(k, n);
        let lp = (phi_raw * phi_raw + psi_half_sum).max(1e-30);
        let norm = 1.0 / libm::sqrt(lp);

        match scale_idx {
            None => phi_raw * norm,
            Some(j) => {
                if k == 0 {
                    return 0.0;
                }
                let nf = n as f64;
                let omega = 2.0 * core::f64::consts::PI * (k as f64) / nf;
                let scale = libm::pow(2.0, (j as f64) / (self.q_per_octave.max(1) as f64));
                let xi_j = self.xi0 / scale;
                let sig_j = self.sigma0 / scale;
                let raw = self.raw_morlet_at(omega, xi_j, sig_j) * norm;
                if k == n / 2 {
                    // Nyquist bin appears once (weight 1/2 relative to interior pairs 2/N)
                    raw / core::f64::consts::SQRT_2
                } else {
                    raw
                }
            }
        }
    }

    /// Convolve real input (`f_re`, `f_im` in DFT domain) with filter `scale_idx` (`None` = lowpass `phi`,
    /// `Some(j)` = analytic wavelet `psi_j`), writing time-domain modulus (or lowpass) into `out` and
    /// returning time-domain L2 energy `sum |out[t]|^2`.
    fn apply_filter_modulus(
        &self,
        f_hat_re: &[f64],
        f_hat_im: &[f64],
        scale_idx: Option<usize>,
        buf_re: &mut [f64],
        buf_im: &mut [f64],
        out_mod: &mut [f64],
    ) -> Result<f64, CoreOpsError> {
        let n = f_hat_re.len();
        for k in 0..n {
            let h = self.eval_filter_at(k, n, scale_idx);
            buf_re[k] = f_hat_re[k] * h;
            buf_im[k] = f_hat_im[k] * h;
        }
        fft_radix2_in_place(buf_re, buf_im, true)?;
        let mut energy = 0.0;
        for t in 0..n {
            let mag = libm::sqrt(buf_re[t] * buf_re[t] + buf_im[t] * buf_im[t]);
            out_mod[t] = if scale_idx.is_none() { buf_re[t] } else { mag };
            energy += mag * mag;
        }
        Ok(energy)
    }

    /// Run 2nd-order scattering (`S^(0)`, `S^(1)`, `S^(2)`) on power-of-2 real signal `signal`,
    /// writing per-channel flattened normalized L2 scattering feature vector into `s_features`
    /// (`len >= (1 + J + J * J)`) or truncated safely, and returning exact layer energies.
    /// `scratch` must have length `>= 12 * signal.len()`.
    pub fn transform(
        &self,
        signal: &[f64],
        s_features: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<ScatteringOutput, CoreOpsError> {
        let n = signal.len();
        if n < 4 || !n.is_power_of_two() || self.num_scales == 0 {
            return Err(CoreOpsError::InvalidDimension);
        }
        if scratch.len() < self.min_scratch_len(n) {
            return Err(CoreOpsError::BufferTooSmall);
        }
        for s in s_features.iter_mut() {
            *s = 0.0;
        }

        let input_energy: f64 = signal.iter().map(|&v| v * v).sum();

        // Partition 12*n scratch cleanly without heap allocations
        let (f0_re, rest) = scratch.split_at_mut(n);
        let (f0_im, rest) = rest.split_at_mut(n);
        let (u1_sig, rest) = rest.split_at_mut(n);
        let (f1_re, rest) = rest.split_at_mut(n);
        let (f1_im, rest) = rest.split_at_mut(n);
        let (u2_sig, rest) = rest.split_at_mut(n);
        let (b_re, rest) = rest.split_at_mut(n);
        let (b_im, rest) = rest.split_at_mut(n);
        let (s_buf, _) = rest.split_at_mut(n);

        f0_re.copy_from_slice(signal);
        for v in f0_im.iter_mut() {
            *v = 0.0;
        }
        fft_radix2_in_place(f0_re, f0_im, false)?;

        // Order 0: S^(0) = x * phi_J
        let s0_energy = self.apply_filter_modulus(f0_re, f0_im, None, b_re, b_im, s_buf)?;
        if !s_features.is_empty() {
            s_features[0] = libm::sqrt(s0_energy);
        }

        let mut s1_energy = 0.0;
        let mut s2_energy = 0.0;
        let mut u2_residual_energy = 0.0;
        let j_cnt = self.num_scales;

        for j1 in 0..j_cnt {
            let _e_u1 = self.apply_filter_modulus(f0_re, f0_im, Some(j1), b_re, b_im, u1_sig)?;
            // FFT of U1[j1] = |x * psi_{j1}|
            f1_re.copy_from_slice(u1_sig);
            for v in f1_im.iter_mut() {
                *v = 0.0;
            }
            fft_radix2_in_place(f1_re, f1_im, false)?;

            // Order 1: S^(1)[j1] = U1[j1] * phi_J
            let e_s1 = self.apply_filter_modulus(f1_re, f1_im, None, b_re, b_im, s_buf)?;
            s1_energy += e_s1;
            if 1 + j1 < s_features.len() {
                s_features[1 + j1] = libm::sqrt(e_s1);
            }

            // Order 2: U2[j1, j2] = |U1[j1] * psi_{j2}| -> S^(2)[j1, j2] = U2 * phi_J (plus residual HP)
            for j2 in 0..j_cnt {
                let _e_u2 =
                    self.apply_filter_modulus(f1_re, f1_im, Some(j2), b_re, b_im, u2_sig)?;
                b_re.copy_from_slice(u2_sig);
                for v in b_im.iter_mut() {
                    *v = 0.0;
                }
                fft_radix2_in_place(b_re, b_im, false)?;
                let mut e_s2 = 0.0;
                let mut e_res = 0.0;
                for k in 0..n {
                    let h_phi = self.eval_filter_at(k, n, None);
                    let mag2 = (b_re[k] * b_re[k] + b_im[k] * b_im[k]) / (n as f64);
                    e_s2 += mag2 * (h_phi * h_phi);
                    e_res += mag2 * (1.0 - h_phi * h_phi).max(0.0);
                }
                s2_energy += e_s2;
                u2_residual_energy += e_res;
                let feat_idx = 1 + j_cnt + j1 * j_cnt + j2;
                if feat_idx < s_features.len() {
                    s_features[feat_idx] = libm::sqrt(e_s2);
                }
            }
        }

        let total_conserved_energy = s0_energy + s1_energy + s2_energy + u2_residual_energy;
        Ok(ScatteringOutput {
            input_energy,
            s0_energy,
            s1_energy,
            s2_energy,
            u2_residual_energy,
            total_conserved_energy,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lcg_next;

    #[test]
    fn test_scattering_energy_conservation_nonexpansive_and_dilation_stability() {
        let scat = WaveletScattering::default();
        const N: usize = 64;
        const F_LEN: usize = 1 + 5 + 25;
        let mut seed = 42u64;
        let mut f = [0.0f64; N];
        let mut g = [0.0f64; N];
        for i in 0..N {
            let t = (i as f64) / (N as f64);
            f[i] = libm::sin(2.0 * core::f64::consts::PI * 5.0 * t)
                + 0.3 * (lcg_next(&mut seed) - 0.5);
            g[i] = 0.8 * libm::cos(2.0 * core::f64::consts::PI * 3.0 * t)
                + 0.2 * (lcg_next(&mut seed) - 0.5);
        }

        let mut feat_f = [0.0f64; F_LEN];
        let mut feat_g = [0.0f64; F_LEN];
        let mut scratch = [0.0f64; 12 * N];

        let out_f = scat.transform(&f, &mut feat_f, &mut scratch).unwrap();
        let rel_err = libm::fabs(out_f.input_energy - out_f.total_conserved_energy)
            / out_f.input_energy.max(1e-12);
        assert!(
            rel_err < 1e-10,
            "Parseval scattering energy conservation failed: rel_err={rel_err}"
        );

        // Non-expansiveness: ||S(f) - S(g)||_2 <= ||f - g||_2 + tol
        let _out_g = scat.transform(&g, &mut feat_g, &mut scratch).unwrap();
        let diff_in: f64 = libm::sqrt(
            (0..N)
                .map(|i| {
                    let d = f[i] - g[i];
                    d * d
                })
                .sum(),
        );
        let diff_s: f64 = libm::sqrt(
            (0..F_LEN)
                .map(|i| {
                    let d = feat_f[i] - feat_g[i];
                    d * d
                })
                .sum(),
        );
        assert!(
            diff_s <= diff_in + 1e-10,
            "Non-expansiveness violated: ||S(f)-S(g)||={diff_s} > ||f-g||={diff_in}"
        );

        // Dilation stability: compactly supported smooth wavepacket dilated by eps in [-0.2, 0.2]
        let packet = |eps: f64, buf: &mut [f64; N]| {
            for (i, slot) in buf.iter_mut().enumerate() {
                let t = ((i as f64) - 0.5 * (N as f64)) / (1.0 + eps);
                let env = libm::exp(-0.5 * (t / 8.0) * (t / 8.0));
                *slot = env * libm::cos(0.45 * t);
            }
        };
        let mut base_p = [0.0f64; N];
        packet(0.0, &mut base_p);
        let mut feat_base = [0.0f64; F_LEN];
        let out_base = scat
            .transform(&base_p, &mut feat_base, &mut scratch)
            .unwrap();
        let norm_base = libm::sqrt(out_base.input_energy);

        let mut max_rel_change = 0.0f64;
        for eps in [-0.2, -0.1, 0.1, 0.2] {
            let mut dil = [0.0f64; N];
            packet(eps, &mut dil);
            let mut feat_dil = [0.0f64; F_LEN];
            scat.transform(&dil, &mut feat_dil, &mut scratch).unwrap();
            let dist: f64 = libm::sqrt(
                (0..F_LEN)
                    .map(|i| {
                        let d = feat_dil[i] - feat_base[i];
                        d * d
                    })
                    .sum(),
            );
            let ratio = dist / norm_base;
            assert!(
                ratio < 0.85,
                "Dilation stability blowup at eps={eps}: {ratio}"
            );
            if ratio > max_rel_change {
                max_rel_change = ratio;
            }
        }
        assert!(max_rel_change > 0.0 && max_rel_change < 0.85);
    }
}
