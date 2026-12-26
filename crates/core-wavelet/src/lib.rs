// SPDX-License-Identifier: MIT OR Apache-2.0
//! `core-wavelet`: Pure-Rust `#![no_std]` Zero-BLAS Wavelet, Lifting, Scattering,
//! Sheaf Wavelet, WSST2, Multifractal Leaders, Shearlet, and MODWT library (Papers 113–120).

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

#[cfg(feature = "alloc")]
extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

pub use core_ops::CoreOpsError;

pub mod fsst2;
pub mod leaders_multifractal;
pub mod lifting_int;
pub mod lifting_robust;
pub mod modwt;
pub mod rydberg_spectrum;
pub mod scattering;
pub mod sheaf_wavelet;
pub mod shearlet;

/// Shared trait describing a discrete orthonormal/biorthogonal FIR wavelet filter pair.
pub trait WaveletFilter {
    fn name(&self) -> &'static str;
    fn filter_len(&self) -> usize;
    fn lowpass(&self) -> &[f64];
    fn highpass(&self) -> &[f64];
}

/// Shared trait for in-place reversible lifting transforms over scalar sample type `T`.
pub trait LiftingScheme<T> {
    fn forward_in_place(&self, signal: &mut [T], scratch: &mut [T]) -> Result<usize, CoreOpsError>;
    fn inverse_in_place(&self, coeffs: &mut [T], scratch: &mut [T]) -> Result<usize, CoreOpsError>;
}

/// Shared trait for multi-scale wavelet filterbank decomposition.
pub trait MultiScaleBank {
    fn num_scales(&self) -> usize;
    fn min_scratch_len(&self, signal_len: usize) -> usize;
    fn analyze_scales(
        &self,
        signal: &[f64],
        detail_bands: &mut [&mut [f64]],
        approx_out: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), CoreOpsError>;
}

/// Pure `#![no_std]` Zero-Heap iterative radix-2 Cooley–Tukey FFT / IFFT in place.
/// Requires `re.len() == im.len()` and power-of-two length `n >= 1`.
pub(crate) fn fft_radix2_in_place(
    re: &mut [f64],
    im: &mut [f64],
    inverse: bool,
) -> Result<(), CoreOpsError> {
    let n = re.len();
    if n == 0 || im.len() != n || !n.is_power_of_two() {
        return Err(CoreOpsError::InvalidDimension);
    }
    if n == 1 {
        return Ok(());
    }

    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let angle = sign * (2.0 * core::f64::consts::PI / (len as f64));
        let wlen_r = libm::cos(angle);
        let wlen_i = libm::sin(angle);
        let mut start = 0usize;
        while start < n {
            let mut wr = 1.0;
            let mut wi = 0.0;
            for k in 0..half {
                let u_idx = start + k;
                let v_idx = u_idx + half;
                let tr = re[v_idx] * wr - im[v_idx] * wi;
                let ti = re[v_idx] * wi + im[v_idx] * wr;
                re[v_idx] = re[u_idx] - tr;
                im[v_idx] = im[u_idx] - ti;
                re[u_idx] += tr;
                im[u_idx] += ti;
                let next_wr = wr * wlen_r - wi * wlen_i;
                wi = wr * wlen_i + wi * wlen_r;
                wr = next_wr;
            }
            start += len;
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0 / (n as f64);
        for v in re.iter_mut() {
            *v *= inv_n;
        }
        for v in im.iter_mut() {
            *v *= inv_n;
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn lcg_next(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*state >> 11) as f64) / ((1u64 << 53) as f64)
}
