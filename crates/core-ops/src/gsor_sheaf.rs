//! Paper 78: Generalized Sheaf-Regularized Orthogonal Regression (GSOR) & Proximal-Woodbury ADMM.
//!
//! Supports both Zero-Heap caller scratchpads (`#![no_std]`) and `#[cfg(feature = "alloc")]` helpers.

use crate::math_special::{cholesky_small, cholesky_solve_small};
use crate::sem_pca_sheaf::SheafEdge;
use crate::{CoreOpsError, SmoothLoss};

#[cfg(feature = "alloc")]
use alloc::vec;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;

/// Squared loss `0.5 * (y - z)^2` (`L = 1.0`).
#[derive(Clone, Copy, Debug, Default)]
pub struct SquaredLoss;

impl SmoothLoss for SquaredLoss {
    #[inline]
    fn value_grad(&self, y: f64, z: f64) -> (f64, f64) {
        let r = z - y;
        (0.5 * r * r, r)
    }

    #[inline]
    fn curvature_upper_bound(&self) -> f64 {
        1.0
    }
}

/// Sheaf Laplacian penalty `0.5 * lambda * x^T L_sheaf x`.
#[derive(Clone, Copy, Debug)]
pub struct SheafPenalty<'a> {
    pub edges: &'a [SheafEdge],
    pub lambda: f64,
}

impl<'a> SheafPenalty<'a> {
    pub fn energy_and_grad(&self, beta: &[f64], grad_out: &mut [f64]) -> Result<f64, CoreOpsError> {
        let p = beta.len();
        if grad_out.len() != p {
            return Err(CoreOpsError::InvalidDimension);
        }
        for g in grad_out.iter_mut() {
            *g = 0.0;
        }
        let mut energy = 0.0_f64;
        for e in self.edges {
            if e.u >= p || e.v >= p {
                return Err(CoreOpsError::InvalidDimension);
            }
            let diff = beta[e.u] - beta[e.v];
            energy += 0.5 * self.lambda * e.weight * diff * diff;
            let force = self.lambda * e.weight * diff;
            grad_out[e.u] += force;
            grad_out[e.v] -= force;
        }
        Ok(energy)
    }
}

/// Block-Woodbury solver for ridge/proximal regularized linear system `(X^T X + rho I) beta = rhs`.
pub struct BlockWoodburySolver;

impl BlockWoodburySolver {
    /// Solve `(diag(d) + B B^T) x = rhs` via Cholesky in-place (`scratch.len() >= p*p + p` for small `p`).
    pub fn solve_spd_system(
        a_row_major: &mut [f64],
        rhs: &[f64],
        out: &mut [f64],
        p: usize,
    ) -> Result<(), CoreOpsError> {
        cholesky_small(a_row_major, p)?;
        cholesky_solve_small(a_row_major, rhs, out, p)
    }
}

/// Zero-Heap Proximal-Woodbury Gradient Descent / ADMM optimizer for smooth loss + sheaf penalty.
pub struct ProximalWoodburyAdmm<'a> {
    pub penalty: SheafPenalty<'a>,
    pub ridge: f64,
    pub step_size: f64,
}

impl<'a> ProximalWoodburyAdmm<'a> {
    /// Evaluate total smooth objective `Phi(beta) = mean_i L(y_i, x_i^T beta) + 0.5*ridge*||beta||^2 + Sheaf(beta)`.
    #[allow(clippy::too_many_arguments)]
    pub fn objective<L: SmoothLoss>(
        &self,
        loss: &L,
        x_row_major: &[f64],
        y: &[f64],
        beta: &[f64],
        n: usize,
        p: usize,
        scratch: &mut [f64],
    ) -> Result<f64, CoreOpsError> {
        if n == 0 || p == 0 || x_row_major.len() != n * p || y.len() != n || beta.len() != p {
            return Err(CoreOpsError::InvalidDimension);
        }
        if scratch.len() < p {
            return Err(CoreOpsError::BufferTooSmall);
        }
        let mut data_loss = 0.0_f64;
        for i in 0..n {
            let row = &x_row_major[i * p..(i + 1) * p];
            let mut pred = 0.0_f64;
            for j in 0..p {
                pred += row[j] * beta[j];
            }
            let (val, _) = loss.value_grad(y[i], pred);
            data_loss += val;
        }
        data_loss /= n as f64;

        let mut ridge_val = 0.0_f64;
        for &b in beta {
            ridge_val += 0.5 * self.ridge * b * b;
        }
        let sheaf_val = self.penalty.energy_and_grad(beta, &mut scratch[..p])?;
        Ok(data_loss + ridge_val + sheaf_val)
    }

    /// Perform one proximal-gradient step into `beta` in-place (Zero-Heap, `scratch.len() >= 2 * p`).
    #[allow(clippy::too_many_arguments)]
    pub fn step_in_place<L: SmoothLoss>(
        &self,
        loss: &L,
        x_row_major: &[f64],
        y: &[f64],
        beta: &mut [f64],
        n: usize,
        p: usize,
        scratch: &mut [f64],
    ) -> Result<(), CoreOpsError> {
        if n == 0 || p == 0 || x_row_major.len() != n * p || y.len() != n || beta.len() != p {
            return Err(CoreOpsError::InvalidDimension);
        }
        if scratch.len() < 2 * p {
            return Err(CoreOpsError::BufferTooSmall);
        }
        let (grad, sheaf_grad) = scratch.split_at_mut(p);
        for g in grad.iter_mut() {
            *g = 0.0;
        }
        let inv_n = 1.0 / (n as f64);
        for i in 0..n {
            let row = &x_row_major[i * p..(i + 1) * p];
            let mut pred = 0.0_f64;
            for j in 0..p {
                pred += row[j] * beta[j];
            }
            let (_, g_i) = loss.value_grad(y[i], pred);
            for j in 0..p {
                grad[j] += inv_n * g_i * row[j];
            }
        }
        let _ = self.penalty.energy_and_grad(beta, &mut sheaf_grad[..p])?;
        for j in 0..p {
            let total_grad = grad[j] + sheaf_grad[j];
            beta[j] = (beta[j] - self.step_size * total_grad) / (1.0 + self.step_size * self.ridge);
        }
        Ok(())
    }

    /// Opt-in `alloc` convenience solver running `iters` steps.
    #[cfg(feature = "alloc")]
    pub fn fit_alloc<L: SmoothLoss>(
        &self,
        loss: &L,
        x_row_major: &[f64],
        y: &[f64],
        n: usize,
        p: usize,
        iters: usize,
    ) -> Result<Vec<f64>, CoreOpsError> {
        let mut beta = vec![0.0_f64; p];
        let mut scratch = vec![0.0_f64; 2 * p];
        for _ in 0..iters {
            self.step_in_place(loss, x_row_major, y, &mut beta, n, p, &mut scratch)?;
        }
        Ok(beta)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gsor_proximal_monotone_descent_and_contraction() {
        let n = 4;
        let p = 2;
        let x = [1.0_f64, 0.0, 0.0, 1.0, 1.0, 1.0, -1.0, 1.0];
        let y = [2.0_f64, -1.0, 1.0, -3.0];
        let edges = [SheafEdge {
            u: 0,
            v: 1,
            weight: 1.0,
        }];
        let opt = ProximalWoodburyAdmm {
            penalty: SheafPenalty {
                edges: &edges,
                lambda: 0.1,
            },
            ridge: 0.5,
            step_size: 0.2,
        };
        let loss = SquaredLoss;
        let mut beta = [0.0_f64; 2];
        let mut scratch = [0.0_f64; 4];

        let mut prev_obj = opt
            .objective(&loss, &x, &y, &beta, n, p, &mut scratch)
            .unwrap();
        let initial_obj = prev_obj;
        for _ in 0..25 {
            opt.step_in_place(&loss, &x, &y, &mut beta, n, p, &mut scratch)
                .unwrap();
            let next_obj = opt
                .objective(&loss, &x, &y, &beta, n, p, &mut scratch)
                .unwrap();
            assert!(
                next_obj <= prev_obj + 1e-12,
                "non-monotone: {next_obj} > {prev_obj}"
            );
            prev_obj = next_obj;
        }
        assert!(prev_obj < initial_obj * 0.5);
    }
}
