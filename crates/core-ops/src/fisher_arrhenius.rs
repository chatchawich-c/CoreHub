// SPDX-License-Identifier: MIT OR Apache-2.0
//! Fisher-Rao Information Geometry, KCE Conditioning & Hyperbolic `H^3` Distance (Paper 111).
//! Pure `#![no_std]` Zero-BLAS arithmetic reusing `math_special::cholesky_*`.

use crate::math_special::{cholesky_small, cholesky_solve_small};
use crate::CoreOpsError;

/// Maximum symmetric dimension supported by Zero-Heap Jacobi eigensolver (`<= 8`).
const MAX_JACOBI_DIM: usize = 8;

/// Compute spectral condition number `kappa(I) = lambda_max / lambda_min` of symmetric
/// positive-(semi)definite Fisher matrix `info_mat` (`dim x dim`, `1 <= dim <= 8`) via Jacobi rotations.
/// Returns `f64::INFINITY` if `lambda_min <= 1e-15`.
pub fn kce_condition_number(info_mat: &[f64], dim: usize) -> Result<f64, CoreOpsError> {
    if dim == 0 || dim > MAX_JACOBI_DIM || info_mat.len() < dim * dim {
        return Err(CoreOpsError::InvalidDimension);
    }
    if dim == 1 {
        return Ok(if info_mat[0] > 0.0 {
            1.0
        } else {
            f64::INFINITY
        });
    }
    let mut a = [0.0f64; MAX_JACOBI_DIM * MAX_JACOBI_DIM];
    for i in 0..dim {
        for j in 0..dim {
            a[i * dim + j] = 0.5 * (info_mat[i * dim + j] + info_mat[j * dim + i]);
        }
    }
    let max_sweeps = 64 * dim * dim;
    for _ in 0..max_sweeps {
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_off = 0.0f64;
        for i in 0..dim {
            for j in (i + 1)..dim {
                let val = libm::fabs(a[i * dim + j]);
                if val > max_off {
                    max_off = val;
                    p = i;
                    q = j;
                }
            }
        }
        if max_off <= 1e-14 {
            break;
        }
        let app = a[p * dim + p];
        let aqq = a[q * dim + q];
        let apq = a[p * dim + q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + libm::sqrt(1.0 + tau * tau))
        } else {
            -1.0 / (-tau + libm::sqrt(1.0 + tau * tau))
        };
        let c = 1.0 / libm::sqrt(1.0 + t * t);
        let s = t * c;

        a[p * dim + p] = app - t * apq;
        a[q * dim + q] = aqq + t * apq;
        a[p * dim + q] = 0.0;
        a[q * dim + p] = 0.0;

        for r in 0..dim {
            if r != p && r != q {
                let arp = a[r * dim + p];
                let arq = a[r * dim + q];
                let nrp = c * arp - s * arq;
                let nrq = s * arp + c * arq;
                a[r * dim + p] = nrp;
                a[p * dim + r] = nrp;
                a[r * dim + q] = nrq;
                a[q * dim + r] = nrq;
            }
        }
    }

    let mut l_min = f64::INFINITY;
    let mut l_max = 0.0f64;
    for i in 0..dim {
        let lam = a[i * dim + i];
        if lam < l_min {
            l_min = lam;
        }
        if lam > l_max {
            l_max = lam;
        }
    }
    if l_min <= 1e-15 {
        Ok(f64::INFINITY)
    } else {
        Ok(l_max / l_min)
    }
}

/// Harmonic reference centering for Arrhenius design inverse temperatures `inv_temps = 1 / T_i`:
/// computes `beta_ref = mean(inv_temps)` and stores orthogonalized `out_centered[i] = inv_temps[i] - beta_ref`.
/// Returns harmonic reference temperature `T_ref = 1 / beta_ref`.
pub fn harmonic_ref_orthogonalize(
    inv_temps: &[f64],
    out_centered: &mut [f64],
) -> Result<f64, CoreOpsError> {
    let n = inv_temps.len();
    if n == 0 || out_centered.len() < n {
        return Err(CoreOpsError::InvalidDimension);
    }
    let mut beta_mean = 0.0;
    for &b in inv_temps {
        beta_mean += b;
    }
    beta_mean /= n as f64;
    for i in 0..n {
        out_centered[i] = inv_temps[i] - beta_mean;
    }
    Ok(if libm::fabs(beta_mean) > 1e-15 {
        1.0 / beta_mean
    } else {
        f64::INFINITY
    })
}

/// Exact hyperbolic `H^3` upper half-space Fisher-Rao geodesic distance
/// `d_{H^3}((x1, y1, z1), (x2, y2, z2)) = arcosh(1 + (dx^2 + dy^2 + dz^2) / (2 z1 z2))`
/// for scale components `z1, z2 > 0`.
pub fn fisher_rao_hyperbolic_distance(p1: &[f64; 3], p2: &[f64; 3]) -> Result<f64, CoreOpsError> {
    if p1[2] <= 0.0 || p2[2] <= 0.0 {
        return Err(CoreOpsError::InvalidConfig);
    }
    let dx = p1[0] - p2[0];
    let dy = p1[1] - p2[1];
    let dz = p1[2] - p2[2];
    let arg = 1.0 + (dx * dx + dy * dy + dz * dz) / (2.0 * p1[2] * p2[2]);
    Ok(libm::acosh(arg.max(1.0)))
}

/// Preconditioned natural-gradient step `params -= lr * I^{-1} grad` via Cholesky factorization.
/// Requires `chol_scratch.len() >= dim * dim + dim` (`chol` + `step` workspace).
/// Returns Euclidean norm `||I^{-1} grad||_2`.
pub fn natural_gradient_step(
    fisher_mat: &[f64],
    grad: &[f64],
    params: &mut [f64],
    lr: f64,
    dim: usize,
    chol_scratch: &mut [f64],
) -> Result<f64, CoreOpsError> {
    if dim == 0 || fisher_mat.len() < dim * dim || grad.len() < dim || params.len() < dim {
        return Err(CoreOpsError::InvalidDimension);
    }
    if chol_scratch.len() < dim * dim + dim {
        return Err(CoreOpsError::BufferTooSmall);
    }
    let (chol, rest) = chol_scratch.split_at_mut(dim * dim);
    let step = &mut rest[..dim];
    chol.copy_from_slice(&fisher_mat[..dim * dim]);
    cholesky_small(chol, dim)?;
    cholesky_solve_small(chol, grad, step, dim)?;
    let mut step_norm2 = 0.0;
    for i in 0..dim {
        step_norm2 += step[i] * step[i];
        params[i] -= lr * step[i];
    }
    Ok(libm::sqrt(step_norm2))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_thm111_kappa_gt_1e7_one_step_natural_gradient_and_h3_metric() {
        // Narrow thermal window [300K..305K] -> huge condition number > 1e7 for [1, beta]
        let inv_t = [1.0 / 300.0, 1.0 / 301.5, 1.0 / 303.0, 1.0 / 304.5];
        let mut fisher = [0.0f64; 4];
        for &b in &inv_t {
            fisher[0] += 1.0;
            fisher[1] += b;
            fisher[2] += b;
            fisher[3] += b * b;
        }
        let kappa_raw = kce_condition_number(&fisher, 2).unwrap();
        assert!(
            kappa_raw > 1e7,
            "Expected severe Fisher ill-conditioning kappa > 1e7, got {kappa_raw}"
        );

        // Harmonic reference centering orthogonalizes off-diagonal Fisher term to 0
        let mut centered = [0.0f64; 4];
        let t_ref = harmonic_ref_orthogonalize(&inv_t, &mut centered).unwrap();
        assert!(t_ref > 300.0 && t_ref < 305.0);
        let mut off_diag = 0.0;
        for &c in &centered {
            off_diag += c;
        }
        assert!(libm::fabs(off_diag) < 1e-12);

        // Quadratic target loss f(theta) = 0.5 * (theta - theta*)^T I (theta - theta*)
        // Natural gradient with lr = 1.0 converges in ONE step even for kappa(I) > 1e7!
        let theta_star = [12.0, -3500.0];
        let mut theta = [0.0, 0.0];
        let mut grad = [0.0f64; 2];
        for r in 0..2 {
            let mut g = 0.0;
            for c in 0..2 {
                g += fisher[r * 2 + c] * (theta[c] - theta_star[c]);
            }
            grad[r] = g;
        }
        let mut scratch = [0.0f64; 6];
        let step_norm = natural_gradient_step(&fisher, &grad, &mut theta, 1.0, 2, &mut scratch)
            .expect("Natural gradient Cholesky must succeed for SPD Fisher");
        assert!(step_norm.is_finite());
        let err0 = libm::fabs(theta[0] - theta_star[0]);
        let err1 = libm::fabs(theta[1] - theta_star[1]);
        assert!(
            err0 < 1e-6 && err1 < 1e-4,
            "1-step natural gradient error too large: err0={err0}, err1={err1}"
        );

        // H^3 metric properties: zero self-distance, symmetry, triangle inequality
        let p1 = [0.5, -1.2, 0.8];
        let p2 = [1.4, 0.7, 1.5];
        let p3 = [-0.3, 2.0, 0.4];
        let d11 = fisher_rao_hyperbolic_distance(&p1, &p1).unwrap();
        let d12 = fisher_rao_hyperbolic_distance(&p1, &p2).unwrap();
        let d21 = fisher_rao_hyperbolic_distance(&p2, &p1).unwrap();
        let d23 = fisher_rao_hyperbolic_distance(&p2, &p3).unwrap();
        let d13 = fisher_rao_hyperbolic_distance(&p1, &p3).unwrap();
        assert!(d11 < 1e-12);
        assert!(libm::fabs(d12 - d21) < 1e-12);
        assert!(d13 <= d12 + d23 + 1e-12);
    }
}
