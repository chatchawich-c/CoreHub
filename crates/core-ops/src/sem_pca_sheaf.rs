//! Paper 75: Matrix-Free SEM-PCA-Sheaf (`O(n)` GEMV, `O(n^2)` GEMM, Woodbury-SEM Inverse `O(n + (r+k)^3)`).

use crate::math_special::{cholesky_small, cholesky_solve_small};
use crate::{CoreOpsError, MatrixFreeOp};

/// Edge `(u, v, weight)` on a sparse sheaf graph.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SheafEdge {
    pub u: usize,
    pub v: usize,
    pub weight: f64,
}

/// Matrix-free `W_SPS = diag(d) + U U^T + lambda_sheaf * L_sheaf` (`n x n`).
pub struct SemPcaSheafOp<'a> {
    pub d_diag: &'a [f64],
    pub u_mat: &'a [f64], // n x k row-major
    pub k: usize,
    pub edges: &'a [SheafEdge],
    pub lambda_sheaf: f64,
}

impl<'a> MatrixFreeOp for SemPcaSheafOp<'a> {
    fn dim(&self) -> usize {
        self.d_diag.len()
    }

    fn matvec(&self, x: &[f64], out: &mut [f64]) {
        let mut z = [0.0_f64; 32];
        let _ = self.gemv_with_scratch(x, out, &mut z);
    }
}

impl<'a> SemPcaSheafOp<'a> {
    /// Matrix-free `GEMV` in `O(n * k + |E|)` using caller `scratch` (`len >= k`).
    pub fn gemv_with_scratch(
        &self,
        x: &[f64],
        out: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), CoreOpsError> {
        let n = self.d_diag.len();
        if n == 0 || x.len() != n || out.len() != n || self.u_mat.len() != n * self.k {
            return Err(CoreOpsError::InvalidDimension);
        }
        if scratch.len() < self.k {
            return Err(CoreOpsError::BufferTooSmall);
        }

        for i in 0..n {
            out[i] = self.d_diag[i] * x[i];
        }

        if self.k > 0 {
            let z = &mut scratch[..self.k];
            for item in z.iter_mut() {
                *item = 0.0;
            }
            for (i, &xi) in x.iter().enumerate() {
                let row = &self.u_mat[i * self.k..(i + 1) * self.k];
                for j in 0..self.k {
                    z[j] += row[j] * xi;
                }
            }
            for (i, dst) in out.iter_mut().enumerate() {
                let row = &self.u_mat[i * self.k..(i + 1) * self.k];
                let mut acc = 0.0_f64;
                for j in 0..self.k {
                    acc += row[j] * z[j];
                }
                *dst += acc;
            }
        }

        if self.lambda_sheaf != 0.0 {
            for e in self.edges {
                if e.u >= n || e.v >= n {
                    return Err(CoreOpsError::InvalidDimension);
                }
                let flux = self.lambda_sheaf * e.weight * (x[e.u] - x[e.v]);
                out[e.u] += flux;
                out[e.v] -= flux;
            }
        }
        Ok(())
    }

    /// Exact Woodbury-SEM Inverse `(diag(d) + U U^T)^{-1} rhs` in `O(n k^2 + k^3)`.
    /// `scratch` must have length `>= k * k + 2 * k`.
    pub fn woodbury_inverse(
        &self,
        rhs: &[f64],
        out: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<(), CoreOpsError> {
        let n = self.d_diag.len();
        let k = self.k;
        if n == 0 || rhs.len() != n || out.len() != n || self.u_mat.len() != n * k {
            return Err(CoreOpsError::InvalidDimension);
        }
        if scratch.len() < k * k + 2 * k {
            return Err(CoreOpsError::BufferTooSmall);
        }

        for i in 0..n {
            if libm::fabs(self.d_diag[i]) < 1e-14 {
                return Err(CoreOpsError::SingularMatrix);
            }
            out[i] = rhs[i] / self.d_diag[i];
        }
        if k == 0 {
            return Ok(());
        }

        let (cap, vec_rest) = scratch.split_at_mut(k * k);
        let (v, w) = vec_rest.split_at_mut(k);
        let w = &mut w[..k];

        for item in cap.iter_mut() {
            *item = 0.0;
        }
        for j in 0..k {
            cap[j * k + j] = 1.0;
            v[j] = 0.0;
        }

        for i in 0..n {
            let inv_d = 1.0 / self.d_diag[i];
            let row = &self.u_mat[i * k..(i + 1) * k];
            let oi = out[i];
            for r in 0..k {
                v[r] += row[r] * oi;
                let ur_d = row[r] * inv_d;
                for c in 0..k {
                    cap[r * k + c] += ur_d * row[c];
                }
            }
        }

        cholesky_small(cap, k)?;
        cholesky_solve_small(cap, v, w, k)?;

        for i in 0..n {
            let inv_d = 1.0 / self.d_diag[i];
            let row = &self.u_mat[i * k..(i + 1) * k];
            let mut uw = 0.0_f64;
            for j in 0..k {
                uw += row[j] * w[j];
            }
            out[i] -= inv_d * uw;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn woodbury_sem_matches_dense_inverse_under_1e12() {
        let d = [2.5_f64, 3.2, 1.8, 4.1, 2.9];
        let u = [0.4_f64, -0.2, 0.7, 0.5, -0.3, 0.8, 0.2, -0.6, 0.9, 0.1]; // 5 x 2
        let rhs = [1.0_f64, -2.0, 0.5, 3.0, -1.5];
        let op = SemPcaSheafOp {
            d_diag: &d,
            u_mat: &u,
            k: 2,
            edges: &[],
            lambda_sheaf: 0.0,
        };
        let mut x_wb = [0.0_f64; 5];
        let mut scratch = [0.0_f64; 16];
        op.woodbury_inverse(&rhs, &mut x_wb, &mut scratch).unwrap();

        // Build exact dense A = diag(d) + U U^T and solve directly
        let mut dense = [0.0_f64; 25];
        for i in 0..5 {
            dense[i * 5 + i] = d[i];
            for j in 0..5 {
                dense[i * 5 + j] += u[i * 2] * u[j * 2] + u[i * 2 + 1] * u[j * 2 + 1];
            }
        }
        cholesky_small(&mut dense, 5).unwrap();
        let mut x_dense = [0.0_f64; 5];
        cholesky_solve_small(&dense, &rhs, &mut x_dense, 5).unwrap();

        for i in 0..5 {
            assert!(
                (x_wb[i] - x_dense[i]).abs() < 1e-12,
                "idx={i} wb={} dense={}",
                x_wb[i],
                x_dense[i]
            );
        }
    }
}
