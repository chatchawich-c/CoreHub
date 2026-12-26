// SPDX-License-Identifier: MIT OR Apache-2.0
//! Zero-heap Rydberg series spectral projector using compile-time (`const fn`)
//! `n^{-2}` frequency and `n^{-3}` density-of-states weight tables plus
//! division-free/pow-free trigonometric recurrence (Goertzel-style) in the
//! real-time sample loop.

use core_ops::CoreOpsError;

/// Stack-allocated Rydberg series projector (`N_MAX <= 64`).
#[derive(Clone, Copy, Debug)]
pub struct RydbergSeriesProjector<const N_MAX: usize> {
    inv_n2: [f64; N_MAX],
    weights_n3: [f64; N_MAX],
}

impl<const N_MAX: usize> RydbergSeriesProjector<N_MAX> {
    /// Build compile-time `n^{-2}` table (`n = 1..=N_MAX`).
    pub const fn build_inv_n2() -> [f64; N_MAX] {
        let mut tbl = [0.0f64; N_MAX];
        let mut i = 0usize;
        while i < N_MAX {
            let n = (i + 1) as f64;
            tbl[i] = 1.0 / (n * n);
            i += 1;
        }
        tbl
    }

    /// Build compile-time `w_n = n^{-3}` density-of-states weight table (`n = 1..=N_MAX`).
    pub const fn build_weights_n3() -> [f64; N_MAX] {
        let mut tbl = [0.0f64; N_MAX];
        let mut i = 0usize;
        while i < N_MAX {
            let n = (i + 1) as f64;
            tbl[i] = 1.0 / (n * n * n);
            i += 1;
        }
        tbl
    }

    /// Construct a new projector with compile-time lookup tables.
    pub const fn new() -> Self {
        Self {
            inv_n2: Self::build_inv_n2(),
            weights_n3: Self::build_weights_n3(),
        }
    }

    /// Return read-only access to the `n^{-2}` table.
    #[inline]
    pub const fn inv_n2_table(&self) -> &[f64; N_MAX] {
        &self.inv_n2
    }

    /// Return read-only access to the `w_n = n^{-3}` table.
    #[inline]
    pub const fn weights_n3_table(&self) -> &[f64; N_MAX] {
        &self.weights_n3
    }

    /// Evaluate Goertzel power for angular frequency `omega` (radians/sample)
    /// without calling `pow` or `/` inside the sample loop.
    #[inline]
    pub fn goertzel_power(signal: &[f64], omega: f64) -> Result<f64, CoreOpsError> {
        if signal.is_empty() || !omega.is_finite() {
            return Err(CoreOpsError::InvalidConfig);
        }
        let coeff = 2.0 * libm::cos(omega);
        let mut s1 = 0.0f64;
        let mut s2 = 0.0f64;
        for &x in signal {
            if !x.is_finite() {
                return Err(CoreOpsError::NumericalInstability);
            }
            let s0 = x + coeff * s1 - s2;
            s2 = s1;
            s1 = s0;
        }
        let power = s1 * s1 + s2 * s2 - coeff * s1 * s2;
        if !power.is_finite() {
            return Err(CoreOpsError::NumericalInstability);
        }
        Ok(if power > 0.0 { power } else { 0.0 })
    }

    /// Evaluate Rydberg transition series energy `S_{n1}(omega_r)` across `n2 = n1+1 ..= N_MAX`.
    ///
    /// Uses precomputed `inv_n2` and `weights_n3` tables (`no pow`, `no div` in loop).
    pub fn series_energy(
        &self,
        signal: &[f64],
        n1: usize,
        omega_r: f64,
    ) -> Result<f64, CoreOpsError> {
        if N_MAX == 0 || N_MAX > 64 {
            return Err(CoreOpsError::InvalidDimension);
        }
        if n1 == 0 || n1 >= N_MAX || !omega_r.is_finite() || omega_r <= 0.0 {
            return Err(CoreOpsError::InvalidConfig);
        }
        let inv_n1_sq = self.inv_n2[n1 - 1];
        let mut total = 0.0f64;
        for n2 in (n1 + 1)..=N_MAX {
            let idx = n2 - 1;
            let omega = omega_r * (inv_n1_sq - self.inv_n2[idx]);
            let pwr = Self::goertzel_power(signal, omega)?;
            total += self.weights_n3[idx] * pwr;
        }
        if !total.is_finite() {
            return Err(CoreOpsError::NumericalInstability);
        }
        Ok(total)
    }
}

impl<const N_MAX: usize> Default for RydbergSeriesProjector<N_MAX> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rydberg_tables_and_goertzel_resonance() {
        const PROJ: RydbergSeriesProjector<16> = RydbergSeriesProjector::<16>::new();
        assert!((PROJ.inv_n2_table()[0] - 1.0).abs() <= 1e-15);
        assert!((PROJ.inv_n2_table()[1] - 0.25).abs() <= 1e-15);
        assert!((PROJ.weights_n3_table()[1] - 0.125).abs() <= 1e-15);

        // Synthesize pure tone matching transition (n1=1 -> n2=2) with omega_r = 1.6
        let omega_r = 1.6f64;
        let omega_target = omega_r * (1.0 - 0.25);
        let mut sig = [0.0f64; 128];
        for (t, v) in sig.iter_mut().enumerate() {
            *v = libm::cos(omega_target * (t as f64));
        }

        let e_on = PROJ.series_energy(&sig, 1, omega_r).unwrap();
        let e_off = PROJ.series_energy(&sig, 1, 0.9).unwrap();
        assert!(e_on > e_off * 10.0, "e_on={e_on}, e_off={e_off}");

        // Fail-closed checks
        sig[10] = f64::NAN;
        assert!(PROJ.series_energy(&sig, 1, omega_r).is_err());
        assert!(PROJ.series_energy(&[1.0, 2.0], 0, omega_r).is_err());
    }
}
