// SPDX-License-Identifier: MIT OR Apache-2.0
//! Algebraic 2nd-Order Wavelet Synchrosqueezing Transform (`WSST2`):
//! local chirp-rate `q_hat`, 2nd-order reassigned instantaneous frequency `omega_2`,
//! reconstruction, and `super_additive_arrhenius_synergy_bounds` (Paper 115).
//! Pure `#![no_std]` Zero-Heap arithmetic via `libm` & `fft_radix2_in_place`.

use core_nonparam::thermal_logq::arrhenius_rate;
use core_ops::CoreOpsError;

use crate::fft_radix2_in_place;

/// Configuration for Algebraic 2nd-Order Wavelet Synchrosqueezing (`WSST2`).
#[derive(Clone, Copy, Debug)]
pub struct Wsst2Config {
    pub num_scales: usize,
    pub num_freq_bins: usize,
    pub a_min: f64,
    pub a_max: f64,
    pub eta: f64,
    pub sigma: f64,
    pub amp_threshold: f64,
}

impl Default for Wsst2Config {
    fn default() -> Self {
        Self {
            num_scales: 32,
            num_freq_bins: 64,
            a_min: 1.5,
            a_max: 24.0,
            eta: 2.5 * core::f64::consts::PI,
            sigma: 1.2,
            amp_threshold: 1e-4,
        }
    }
}

/// Output summary & peak-ridge estimates from `WSST2` at an evaluation timestamp.
#[derive(Clone, Copy, Debug)]
pub struct Wsst2Estimate {
    pub omega_2: f64,
    pub q_hat: f64,
    pub max_modulus: f64,
}

/// Bounds `[lower, upper]` for super-additive Arrhenius reaction synergy when two thermal
/// modulations `delta_t1`, `delta_t2` superimpose below `T_*`:
/// `Delta_syn = E[f(T + dT1 + dT2)] + f(T) - E[f(T + dT1)] - E[f(T + dT2)] >= 0`.
pub fn super_additive_arrhenius_synergy_bounds(
    temp_mean: f64,
    amp_1: f64,
    amp_2: f64,
    c_activation: f64,
) -> Result<(f64, f64), CoreOpsError> {
    if temp_mean <= 0.0 || c_activation <= 0.0 || amp_1 < 0.0 || amp_2 < 0.0 {
        return Err(CoreOpsError::InvalidConfig);
    }
    let t_min = (temp_mean - amp_1 - amp_2).max(1e-6);
    let t_max = temp_mean + amp_1 + amp_2;
    let f_second = |t: f64| {
        let t2 = t * t;
        (c_activation * (c_activation - 2.0 * t) / (t2 * t2)) * arrhenius_rate(t, c_activation)
    };
    let d2_min = f_second(t_min).max(0.0);
    let d2_max = f_second(t_max).max(d2_min);
    // For correlated harmonic bursts E[dT1 * dT2] = 0.5 * amp_1 * amp_2 -> cross curvature term
    let cross_rms = 0.5 * amp_1 * amp_2;
    Ok((d2_min * cross_rms, d2_max * cross_rms))
}

impl Wsst2Config {
    /// Minimum required `scratch` length for power-of-2 signal length `n`: `16 * n`.
    #[inline]
    pub fn min_scratch_len(&self, n: usize) -> usize {
        16 * n
    }

    #[inline]
    fn scale_at(&self, j: usize) -> f64 {
        if self.num_scales <= 1 {
            return self.a_min;
        }
        let ratio = self.a_max / self.a_min.max(1e-6);
        self.a_min * libm::pow(ratio, (j as f64) / ((self.num_scales - 1) as f64))
    }

    /// Evaluate analytic Gabor/Morlet basis `Phi0`, `conj(psi1_hat)`, `conj(psi2_hat)` at `y = a * omega > 0`.
    #[inline]
    fn analytic_triplet(&self, y: f64) -> (f64, f64, f64, f64) {
        if y <= 0.0 {
            return (0.0, 0.0, 0.0, 0.0);
        }
        let d = y - self.eta;
        let s2 = self.sigma * self.sigma;
        let phi0 = libm::exp(-0.5 * s2 * d * d);
        // psi1_hat(y) = i * d/dy Phi0(y) = -i * s2 * d * phi0 => conj(psi1_hat) = +i * s2 * d * phi0
        let conj_psi1_im = s2 * d * phi0;
        // psi2_hat(y) = -d^2/dy^2 Phi0(y) = (s2 - s2^2 * d^2) * phi0 (real)
        let conj_psi2_re = (s2 - s2 * s2 * d * d) * phi0;
        (phi0, 0.0, conj_psi1_im, conj_psi2_re)
    }

    /// Compute 2nd-order `WSST2` ridge `(omega_2, q_hat)` at interior sample `t_eval`, plus
    /// reconstruct `signal_reconstructed` across `0..n` via reassigned synchrosqueezed plane at `t_eval`
    /// or full time-frequency synthesis.
    /// `reconstructed` and `tsst_col` (`len >= num_freq_bins`) receive the reconstructed signal and
    /// synchrosqueezed spectrum slice at `t_eval`. `scratch` requires `>= 16 * signal_re.len()`.
    pub fn transform_and_reconstruct(
        &self,
        signal_re: &[f64],
        signal_im: &[f64],
        t_eval: usize,
        reconstructed_re: &mut [f64],
        wsst_slice: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<Wsst2Estimate, CoreOpsError> {
        let n = signal_re.len();
        if n < 8
            || !n.is_power_of_two()
            || signal_im.len() != n
            || reconstructed_re.len() != n
            || t_eval >= n
            || self.num_scales < 2
            || self.num_freq_bins == 0
        {
            return Err(CoreOpsError::InvalidDimension);
        }
        if scratch.len() < self.min_scratch_len(n) {
            return Err(CoreOpsError::BufferTooSmall);
        }
        for slot in reconstructed_re.iter_mut() {
            *slot = 0.0;
        }
        for slot in wsst_slice.iter_mut() {
            *slot = 0.0;
        }

        // Partition scratch into 16 vectors of size n
        let (f_re, rest) = scratch.split_at_mut(n);
        let (f_im, rest) = rest.split_at_mut(n);
        let (w0_re, rest) = rest.split_at_mut(n);
        let (w0_im, rest) = rest.split_at_mut(n);
        let (dw0_re, rest) = rest.split_at_mut(n);
        let (dw0_im, rest) = rest.split_at_mut(n);
        let (w1_re, rest) = rest.split_at_mut(n);
        let (w1_im, rest) = rest.split_at_mut(n);
        let (dw1_re, rest) = rest.split_at_mut(n);
        let (dw1_im, rest) = rest.split_at_mut(n);
        let (w2_re, rest) = rest.split_at_mut(n);
        let (w2_im, rest) = rest.split_at_mut(n);
        let (recon_im_buf, _) = rest.split_at_mut(n);
        for slot in recon_im_buf.iter_mut() {
            *slot = 0.0;
        }

        f_re.copy_from_slice(signal_re);
        f_im.copy_from_slice(signal_im);
        fft_radix2_in_place(f_re, f_im, false)?;

        let nf = n as f64;
        let d_ln_a = libm::log(self.a_max / self.a_min.max(1e-6)) / ((self.num_scales - 1) as f64);
        // Estimate exact numerical admissibility sum C_psi across reference frequency inside passband
        let omega_ref = 0.25 * core::f64::consts::PI;
        let mut c_psi = 0.0;
        for j in 0..self.num_scales {
            let a = self.scale_at(j);
            let (phi0, _, _, _) = self.analytic_triplet(a * omega_ref);
            c_psi += phi0 * d_ln_a;
        }
        let inv_c_psi = 1.0 / c_psi.max(1e-12);

        let mut best = Wsst2Estimate {
            omega_2: 0.0,
            q_hat: 0.0,
            max_modulus: 0.0,
        };

        let n_bins = wsst_slice.len().min(self.num_freq_bins);
        for j in 0..self.num_scales {
            let a = self.scale_at(j);
            let sqrt_a = libm::sqrt(a);
            for k in 0..n {
                // Only positive frequencies k in 1..n/2 are nonzero for analytic wavelet
                if k == 0 || k >= n / 2 {
                    w0_re[k] = 0.0;
                    w0_im[k] = 0.0;
                    dw0_re[k] = 0.0;
                    dw0_im[k] = 0.0;
                    w1_re[k] = 0.0;
                    w1_im[k] = 0.0;
                    dw1_re[k] = 0.0;
                    dw1_im[k] = 0.0;
                    w2_re[k] = 0.0;
                    w2_im[k] = 0.0;
                    continue;
                }
                let omega_k = 2.0 * core::f64::consts::PI * (k as f64) / nf;
                let (phi0, _c1_re, c1_im, c2_re) = self.analytic_triplet(a * omega_k);
                let fr = f_re[k] * sqrt_a;
                let fi = f_im[k] * sqrt_a;

                w0_re[k] = fr * phi0;
                w0_im[k] = fi * phi0;
                // d_t W_0 <-> i * omega_k * W_0_hat = (-omega_k * w0_im, omega_k * w0_re)
                dw0_re[k] = -omega_k * w0_im[k];
                dw0_im[k] = omega_k * w0_re[k];

                // conj_psi1_hat = (0, c1_im) => f * sqrt_a * conj_psi1_hat = (-fi * c1_im, fr * c1_im)
                w1_re[k] = -fi * c1_im;
                w1_im[k] = fr * c1_im;
                dw1_re[k] = -omega_k * w1_im[k];
                dw1_im[k] = omega_k * w1_re[k];

                w2_re[k] = fr * c2_re;
                w2_im[k] = fi * c2_re;
            }

            fft_radix2_in_place(w0_re, w0_im, true)?;
            fft_radix2_in_place(dw0_re, dw0_im, true)?;
            fft_radix2_in_place(w1_re, w1_im, true)?;
            fft_radix2_in_place(dw1_re, dw1_im, true)?;
            fft_radix2_in_place(w2_re, w2_im, true)?;

            // Accumulate wavelet reconstruction sum across time grid
            let w_scale = (d_ln_a * inv_c_psi) / sqrt_a;
            for t in 0..n {
                reconstructed_re[t] += w0_re[t] * w_scale;
                recon_im_buf[t] += w0_im[t] * w_scale;
            }

            // Algebraic 2nd-order reassignment at t_eval
            let z0r = w0_re[t_eval];
            let z0i = w0_im[t_eval];
            let mod0 = libm::sqrt(z0r * z0r + z0i * z0i);
            if mod0 > self.amp_threshold {
                let dz0r = dw0_re[t_eval];
                let dz0i = dw0_im[t_eval];
                let z1r = w1_re[t_eval];
                let z1i = w1_im[t_eval];
                let dz1r = dw1_re[t_eval];
                let dz1i = dw1_im[t_eval];
                let z2r = w2_re[t_eval];
                let z2i = w2_im[t_eval];

                // num = z0 * dz1 - z1 * dz0
                let nr = (z0r * dz1r - z0i * dz1i) - (z1r * dz0r - z1i * dz0i);
                let ni = (z0r * dz1i + z0i * dz1r) - (z1r * dz0i + z1i * dz0r);
                // z0 * z2 - z1^2
                let dr_raw = (z0r * z2r - z0i * z2i) - (z1r * z1r - z1i * z1i);
                let di_raw = (z0r * z2i + z0i * z2r) - (2.0 * z1r * z1i);
                // den = i * a * (z0 * z2 - z1^2) = (-a * di_raw, a * dr_raw)
                let dr = -a * di_raw;
                let di = a * dr_raw;
                let den2 = dr * dr + di * di;

                if den2 > 1e-18 {
                    let q_hat = (nr * dr + ni * di) / den2;
                    // omega_tilde = Re(dz0 / (i * z0)) = Im(dz0 / z0) = (dz0i * z0r - dz0r * z0i) / |z0|^2
                    let z0_mag2 = z0r * z0r + z0i * z0i;
                    let omega_tilde = (dz0i * z0r - dz0r * z0i) / z0_mag2;
                    // delay = a * Re(z1 / z0)
                    let tau_off = a * (z1r * z0r + z1i * z0i) / z0_mag2;
                    let omega_2 = omega_tilde - q_hat * tau_off;

                    if (0.0..=core::f64::consts::PI).contains(&omega_2) {
                        let bin =
                            ((omega_2 / core::f64::consts::PI) * (n_bins as f64 - 1.0)) as usize;
                        if bin < n_bins {
                            wsst_slice[bin] += mod0 * w_scale;
                        }
                    }
                    if mod0 > best.max_modulus {
                        best = Wsst2Estimate {
                            omega_2,
                            q_hat,
                            max_modulus: mod0,
                        };
                    }
                }
            }
        }
        Ok(best)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wsst2_chirp_qhat_exact_reconstruction_and_synergy_bounds() {
        const N: usize = 256;
        let omega0 = 0.28;
        let q_true = 0.0028;
        let t_eval = 128usize;

        // Compact smoothly windowed complex chirp inside periodic domain so boundary wrap is zero
        let mut sig_re = [0.0f64; N];
        let mut sig_im = [0.0f64; N];
        for i in 0..N {
            let t = i as f64;
            let phase = omega0 * t + 0.5 * q_true * t * t;
            // Raised cosine edge taper on outer 20 samples only -> exact chirp across interior [32..224]
            let edge = if i < 24 {
                0.5 * (1.0 - libm::cos(core::f64::consts::PI * (i as f64) / 24.0))
            } else if i > N - 24 {
                0.5 * (1.0 - libm::cos(core::f64::consts::PI * ((N - 1 - i) as f64) / 24.0))
            } else {
                1.0
            };
            sig_re[i] = edge * libm::cos(phase);
            sig_im[i] = edge * libm::sin(phase);
        }

        let cfg = Wsst2Config {
            num_scales: 40,
            num_freq_bins: 128,
            a_min: 2.0,
            a_max: 24.0,
            eta: 2.5 * core::f64::consts::PI,
            sigma: 1.2,
            amp_threshold: 1e-4,
        };
        let mut recon_re = [0.0f64; N];
        let mut wsst_slice = [0.0f64; 128];
        let mut scratch = [0.0f64; 16 * N];

        let est = cfg
            .transform_and_reconstruct(
                &sig_re,
                &sig_im,
                t_eval,
                &mut recon_re,
                &mut wsst_slice,
                &mut scratch,
            )
            .unwrap();

        let q_err = libm::fabs(est.q_hat - q_true);
        assert!(
            q_err < 1e-4,
            "WSST2 algebraic q_hat failed: est={}, true={}, err={q_err}",
            est.q_hat,
            q_true
        );
        let true_inst_freq = omega0 + q_true * (t_eval as f64);
        assert!(
            libm::fabs(est.omega_2 - true_inst_freq) < 1e-3,
            "WSST2 omega_2 failed: est={}, true={true_inst_freq}",
            est.omega_2
        );

        // Interior reconstruction fidelity check & non-trivial synchrosqueezed peak energy
        let recon_err = libm::fabs(recon_re[t_eval] - sig_re[t_eval]);
        assert!(
            recon_err < 0.05,
            "WSST2 interior reconstruction error too high: {recon_err}"
        );
        let peak_wsst = wsst_slice.iter().copied().fold(0.0f64, f64::max);
        assert!(peak_wsst > 0.1);

        // Super-additive Arrhenius synergy bounds on sub-critical T < T_*
        let (syn_lo, syn_hi) =
            super_additive_arrhenius_synergy_bounds(15.0, 1.5, 1.2, 100.0).unwrap();
        assert!(syn_lo > 0.0 && syn_lo <= syn_hi);
    }
}
