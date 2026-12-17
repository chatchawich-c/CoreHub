// SPDX-License-Identifier: MIT OR Apache-2.0
//! Chebyshev Sheaf Wavelet Filterbank built on `core_ops::MatrixFreeOp` (`O(K |E| d^2)`) (Paper 114).
//! Pure `#![no_std]` Zero-Heap implementation with exact global-section annihilation (`L x = 0 => W_j x = 0`).

use core_ops::{CoreOpsError, MatrixFreeOp};

/// Bandpass & scaling Chebyshev sheaf wavelet bank of order `K`.
/// Each bandpass scale `j` enforces `g_j(0) = 0` to machine precision via `c_0 = -sum_{k=1}^K c_k (-1)^k`
/// because `lambda = 0` maps to shifted Chebyshev argument `t = -1` (`T_k(-1) = (-1)^k`).
#[derive(Clone, Copy, Debug)]
pub struct ChebyshevSheafWavelet {
    pub lambda_max: f64,
    pub num_scales: usize,
    pub poly_order: usize,
}

impl Default for ChebyshevSheafWavelet {
    fn default() -> Self {
        Self {
            lambda_max: 4.0,
            num_scales: 3,
            poly_order: 6,
        }
    }
}

impl ChebyshevSheafWavelet {
    /// Required scratch length `>= 4 * op.dim()` (3 Chebyshev recurrence vectors + 1 temporary matvec).
    #[inline]
    pub fn min_scratch_len(&self, dim: usize) -> usize {
        4 * dim
    }

    /// Evaluate low-pass kernel `h(lambda)` on `[0, lambda_max]`.
    #[inline]
    fn lowpass_kernel(&self, lambda: f64) -> f64 {
        let s = (lambda / (0.25 * self.lambda_max.max(1e-12))).max(0.0);
        1.0 / libm::sqrt(1.0 + s * s * s * s)
    }

    /// Evaluate Parseval-tight bandpass kernel `g_j(lambda)` on `[0, lambda_max]`, vanishing at `lambda = 0`.
    fn bandpass_kernel(&self, scale_j: usize, lambda: f64) -> f64 {
        let h2 = self.lowpass_kernel(lambda);
        let residual = (1.0 - h2 * h2).max(0.0);
        if residual <= 0.0 || self.num_scales == 0 {
            return 0.0;
        }
        // Distribute residual energy across J scales with peaked Mexican-hat weights vanishing at lambda = 0
        let x = lambda / self.lambda_max.max(1e-12);
        let mut weights = [0.0f64; 16];
        let j_cnt = self.num_scales.min(16);
        let mut w_sum = 0.0;
        for (idx, w_slot) in weights[..j_cnt].iter_mut().enumerate() {
            let center = (idx as f64 + 1.0) / (j_cnt as f64 + 0.5);
            let diff = (x - center) * (j_cnt as f64 + 1.0);
            let w = libm::exp(-0.5 * diff * diff) * x;
            *w_slot = w * w;
            w_sum += *w_slot;
        }
        if scale_j >= j_cnt || w_sum <= 1e-15 {
            0.0
        } else {
            libm::sqrt(residual * weights[scale_j] / w_sum)
        }
    }

    /// Compute Chebyshev coefficients `coeffs[..=K]` of polynomial approximation to kernel on `[0, lambda_max]`.
    /// When `zero_dc == true`, enforces exact `p(0) = 0` via `c_0 = -sum_{k=1}^K c_k (-1)^k` so `L x = 0` is annihilated.
    fn compute_cheb_coeffs(&self, scale_idx: Option<usize>, coeffs: &mut [f64], zero_dc: bool) {
        let k_ord = self.poly_order.min(coeffs.len().saturating_sub(1));
        for c in coeffs.iter_mut() {
            *c = 0.0;
        }
        let n_quad = k_ord + 16;
        let nf = n_quad as f64;
        for (m, c_slot) in coeffs[..=k_ord].iter_mut().enumerate() {
            let mut sum = 0.0;
            for q in 0..n_quad {
                let theta = core::f64::consts::PI * ((q as f64) + 0.5) / nf;
                let t_node = libm::cos(theta); // in [-1, 1]
                let lam = 0.5 * self.lambda_max * (t_node + 1.0);
                let f_val = match scale_idx {
                    None => self.lowpass_kernel(lam),
                    Some(j) => self.bandpass_kernel(j, lam),
                };
                sum += f_val * libm::cos((m as f64) * theta);
            }
            *c_slot = (if m == 0 { 1.0 } else { 2.0 }) * sum / nf;
        }
        if zero_dc && k_ord >= 1 {
            let mut alt_sum = 0.0;
            for (idx, &cm) in coeffs[1..=k_ord].iter().enumerate() {
                let m = idx + 1;
                let sign = if m % 2 == 1 { -1.0 } else { 1.0 };
                alt_sum += cm * sign;
            }
            coeffs[0] = -alt_sum;
        }
    }

    /// Evaluate exact matrix-free Chebyshev polynomial `p(L) x` into `out`.
    fn apply_cheb_poly<Op: MatrixFreeOp>(
        &self,
        op: &Op,
        coeffs: &[f64],
        x: &[f64],
        out: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), CoreOpsError> {
        let n = op.dim();
        if n == 0 || x.len() != n || out.len() != n {
            return Err(CoreOpsError::InvalidDimension);
        }
        if scratch.len() < self.min_scratch_len(n) || self.lambda_max <= 0.0 {
            return Err(CoreOpsError::BufferTooSmall);
        }
        let k_ord = self.poly_order.min(coeffs.len().saturating_sub(1));
        let (t0, rest) = scratch.split_at_mut(n);
        let (t1, rest) = rest.split_at_mut(n);
        let (t2, mv) = rest.split_at_mut(n);

        // T_0 = x
        t0.copy_from_slice(x);
        for i in 0..n {
            out[i] = coeffs[0] * t0[i];
        }
        if k_ord == 0 {
            return Ok(());
        }

        // T_1 = L_tilde x = (2/lambda_max) L x - x
        let scale = 2.0 / self.lambda_max;
        op.matvec(t0, &mut mv[..n]);
        for i in 0..n {
            t1[i] = scale * mv[i] - t0[i];
            out[i] += coeffs[1] * t1[i];
        }

        for &ck in &coeffs[2..=k_ord] {
            op.matvec(t1, &mut mv[..n]);
            for i in 0..n {
                // T_{k} = 2 L_tilde T_{k-1} - T_{k-2}
                let ltilde = scale * mv[i] - t1[i];
                t2[i] = 2.0 * ltilde - t0[i];
                out[i] += ck * t2[i];
            }
            t0.copy_from_slice(t1);
            t1.copy_from_slice(t2);
        }
        Ok(())
    }

    /// Analyze sheaf signal `x` into `lowpass_out` + `bandpass_outs[..self.num_scales]`.
    pub fn analyze<Op: MatrixFreeOp>(
        &self,
        op: &Op,
        x: &[f64],
        lowpass_out: &mut [f64],
        bandpass_outs: &mut [&mut [f64]],
        scratch: &mut [f64],
    ) -> Result<(), CoreOpsError> {
        if bandpass_outs.len() < self.num_scales || self.poly_order >= 64 {
            return Err(CoreOpsError::InvalidConfig);
        }
        let mut coeffs = [0.0f64; 64];
        self.compute_cheb_coeffs(None, &mut coeffs, false);
        self.apply_cheb_poly(op, &coeffs, x, lowpass_out, scratch)?;
        for (j, band) in bandpass_outs[..self.num_scales].iter_mut().enumerate() {
            self.compute_cheb_coeffs(Some(j), &mut coeffs, true);
            self.apply_cheb_poly(op, &coeffs, x, band, scratch)?;
        }
        Ok(())
    }

    /// Estimate Chebyshev filterbank frame bounds `(A_min, B_max)` over `[0, lambda_max]` on `n_grid` points.
    pub fn frame_bounds_grid(&self, n_grid: usize) -> (f64, f64) {
        let mut c_lp = [0.0f64; 64];
        let mut c_bp = [[0.0f64; 64]; 16];
        self.compute_cheb_coeffs(None, &mut c_lp, false);
        let j_cnt = self.num_scales.min(16);
        for (j, row) in c_bp[..j_cnt].iter_mut().enumerate() {
            self.compute_cheb_coeffs(Some(j), row, true);
        }
        let mut a_min = f64::INFINITY;
        let mut b_max = 0.0f64;
        let k_ord = self.poly_order.min(63);
        let steps = n_grid.max(16);
        for g in 0..=steps {
            let t = -1.0 + 2.0 * (g as f64) / (steps as f64);
            let eval_cheb = |c: &[f64]| {
                let mut t0 = 1.0;
                let mut t1 = t;
                let mut acc = c[0] * t0 + if k_ord >= 1 { c[1] * t1 } else { 0.0 };
                for &ck in &c[2..=k_ord] {
                    let t2 = 2.0 * t * t1 - t0;
                    acc += ck * t2;
                    t0 = t1;
                    t1 = t2;
                }
                acc
            };
            let v_lp = eval_cheb(&c_lp);
            let mut sum_sq = v_lp * v_lp;
            for row in &c_bp[..j_cnt] {
                let v = eval_cheb(row);
                sum_sq += v * v;
            }
            if sum_sq < a_min {
                a_min = sum_sq;
            }
            if sum_sq > b_max {
                b_max = sum_sq;
            }
        }
        (a_min, b_max)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Matrix-free path/cycle sheaf Laplacian operator on `n` nodes with stalk dimension `d = 2`
    /// and edge restriction maps `R_{uv} = w_e * I_2`.
    struct PathSheafOp {
        n_nodes: usize,
        stalk_d: usize,
        edge_weights: [f64; 15],
    }

    impl MatrixFreeOp for PathSheafOp {
        fn dim(&self) -> usize {
            self.n_nodes * self.stalk_d
        }

        fn matvec(&self, x: &[f64], out: &mut [f64]) {
            for v in out.iter_mut() {
                *v = 0.0;
            }
            for e in 0..(self.n_nodes - 1) {
                let w = self.edge_weights[e];
                let u0 = e * self.stalk_d;
                let v0 = (e + 1) * self.stalk_d;
                for c in 0..self.stalk_d {
                    let diff = x[u0 + c] - x[v0 + c];
                    out[u0 + c] += w * diff;
                    out[v0 + c] -= w * diff;
                }
            }
        }
    }

    #[test]
    fn test_sheaf_wavelet_global_section_khop_support_and_perturbed_frame_bounds() {
        let mut weights = [1.0f64; 15];
        let op = PathSheafOp {
            n_nodes: 16,
            stalk_d: 2,
            edge_weights: weights,
        };
        let sw = ChebyshevSheafWavelet {
            lambda_max: 4.5,
            num_scales: 3,
            poly_order: 4,
        };
        let dim = op.dim();
        let mut scratch = [0.0f64; 4 * 32];
        let mut lp = [0.0f64; 32];
        let mut b0 = [0.0f64; 32];
        let mut b1 = [0.0f64; 32];
        let mut b2 = [0.0f64; 32];

        // 1) Global section annihilation: constant vector across stalks (L x = 0)
        let mut global_sec = [0.0f64; 32];
        for i in 0..16 {
            global_sec[2 * i] = 3.5;
            global_sec[2 * i + 1] = -1.25;
        }
        {
            let mut bands: [&mut [f64]; 3] = [&mut b0, &mut b1, &mut b2];
            sw.analyze(&op, &global_sec, &mut lp, &mut bands, &mut scratch)
                .unwrap();
        }
        for (j, band) in [&b0, &b1, &b2].iter().enumerate() {
            let norm: f64 = libm::sqrt(band.iter().map(|&v| v * v).sum());
            assert!(
                norm < 1e-12,
                "Global section not annihilated at scale {j}: norm={norm}"
            );
        }

        // 2) K-hop support localization: Dirac at node 0 must be strictly 0 beyond distance K = 4!
        let mut dirac = [0.0f64; 32];
        dirac[0] = 1.0;
        {
            let mut bands: [&mut [f64]; 3] = [&mut b0, &mut b1, &mut b2];
            sw.analyze(&op, &dirac, &mut lp, &mut bands, &mut scratch)
                .unwrap();
        }
        for node in (sw.poly_order + 1)..16 {
            let mag =
                libm::fabs(lp[2 * node]) + libm::fabs(b0[2 * node]) + libm::fabs(b2[2 * node]);
            assert!(
                mag == 0.0,
                "Exceeded K-hop support at node {node} > K={}: mag={mag}",
                sw.poly_order
            );
        }

        // 3) Unperturbed & perturbed frame bounds verification on actual sheaf energy ratio
        let (a_th, b_th) = sw.frame_bounds_grid(200);
        assert!(
            a_th > 0.1 && b_th < 2.5,
            "Frame bounds degenerate: ({a_th}, {b_th})"
        );

        // Perturb edge weights by +-15% (stays bounded inside spectral cap lambda_max = 4.5)
        for (e, w) in weights.iter_mut().enumerate() {
            *w = if e % 2 == 0 { 1.15 } else { 0.85 };
        }
        let op_pert = PathSheafOp {
            n_nodes: 16,
            stalk_d: 2,
            edge_weights: weights,
        };
        let mut sig = [0.0f64; 32];
        for (i, slot) in sig.iter_mut().enumerate() {
            *slot = libm::sin(0.37 * (i as f64));
        }
        let in_e: f64 = sig.iter().map(|&v| v * v).sum();
        {
            let mut bands: [&mut [f64]; 3] = [&mut b0, &mut b1, &mut b2];
            sw.analyze(&op_pert, &sig, &mut lp, &mut bands, &mut scratch)
                .unwrap();
        }
        let out_e: f64 = lp.iter().map(|&v| v * v).sum::<f64>()
            + b0.iter().map(|&v| v * v).sum::<f64>()
            + b1.iter().map(|&v| v * v).sum::<f64>()
            + b2.iter().map(|&v| v * v).sum::<f64>();
        let ratio = out_e / in_e;
        assert!(
            ratio >= a_th * 0.85 && ratio <= b_th * 1.15,
            "Perturbed frame ratio {ratio} outside frame bounds ({a_th}, {b_th}) for dim={dim}"
        );
    }
}
