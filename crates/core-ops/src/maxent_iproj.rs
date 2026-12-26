// SPDX-License-Identifier: MIT OR Apache-2.0
//! Zero-heap slack-regularized Jaynes MaxEnt I-Projection solver using
//! damped Newton-Raphson with Armijo backtracking on stack arrays.

use crate::CoreOpsError;

/// Stack-allocated Slack-Regularized MaxEnt I-Projection (`K <= 64`, `M <= 8`).
///
/// Minimizes the strictly convex dual objective:
/// `Phi_eps(lam) = ln(sum_k q_k exp(lam^T f_k)) - lam^T alpha + (eps / 2) ||lam||_2^2`
/// where `eps > 0` ensures positive-definite Hessian and unique minimizer.
#[derive(Clone, Debug)]
pub struct SlackMaxEntIProj<const K: usize, const M: usize> {
    pub features: [[f64; K]; M],
    pub eps_slack: f64,
    pub max_iter: usize,
    pub tol: f64,
}

impl<const K: usize, const M: usize> SlackMaxEntIProj<K, M> {
    /// Construct a validated projector. Requires `1 <= K <= 64`, `1 <= M <= 8`, `eps_slack > 0`.
    pub fn new(
        features: [[f64; K]; M],
        eps_slack: f64,
        max_iter: usize,
        tol: f64,
    ) -> Result<Self, CoreOpsError> {
        if K == 0 || K > 64 || M == 0 || M > 8 {
            return Err(CoreOpsError::InvalidDimension);
        }
        if !eps_slack.is_finite()
            || eps_slack <= 0.0
            || !tol.is_finite()
            || tol <= 0.0
            || max_iter == 0
        {
            return Err(CoreOpsError::InvalidConfig);
        }
        for row in &features {
            for &v in row {
                if !v.is_finite() {
                    return Err(CoreOpsError::NumericalInstability);
                }
            }
        }
        Ok(Self {
            features,
            eps_slack,
            max_iter,
            tol,
        })
    }

    /// Evaluate tilted distribution `p_k(lam)` and dual objective `Phi_eps(lam)`.
    fn eval_dual(
        &self,
        prior: &[f64; K],
        target: &[f64; M],
        lam: &[f64; M],
        p_out: &mut [f64; K],
    ) -> Result<f64, CoreOpsError> {
        let mut eta = [0.0f64; K];
        let mut max_eta = f64::NEG_INFINITY;
        for (k, eta_k) in eta.iter_mut().enumerate() {
            if prior[k] <= 0.0 {
                *eta_k = f64::NEG_INFINITY;
                continue;
            }
            let mut dot = libm::log(prior[k]);
            for (m, &lam_m) in lam.iter().enumerate() {
                dot += lam_m * self.features[m][k];
            }
            if !dot.is_finite() {
                return Err(CoreOpsError::NumericalInstability);
            }
            *eta_k = dot;
            if dot > max_eta {
                max_eta = dot;
            }
        }
        if !max_eta.is_finite() {
            return Err(CoreOpsError::InvalidConfig);
        }

        let mut sum_w = 0.0f64;
        for (k, p_k) in p_out.iter_mut().enumerate() {
            let w = if prior[k] <= 0.0 {
                0.0
            } else {
                libm::exp(eta[k] - max_eta)
            };
            *p_k = w;
            sum_w += w;
        }
        if !sum_w.is_finite() || sum_w <= 0.0 {
            return Err(CoreOpsError::NumericalInstability);
        }
        let inv_z = 1.0 / sum_w;
        for p_k in p_out.iter_mut() {
            *p_k *= inv_z;
        }

        let mut phi = max_eta + libm::log(sum_w);
        for (m, &lam_m) in lam.iter().enumerate() {
            phi -= lam_m * target[m];
            phi += 0.5 * self.eps_slack * lam_m * lam_m;
        }
        if !phi.is_finite() {
            return Err(CoreOpsError::NumericalInstability);
        }
        Ok(phi)
    }

    /// Solve `H * step = rhs` on stack (`M <= 8`) via Cholesky factorization.
    fn solve_spd(hess: &[[f64; M]; M], rhs: &[f64; M]) -> Result<[f64; M], CoreOpsError> {
        let mut l = [[0.0f64; M]; M];
        for i in 0..M {
            for j in 0..=i {
                let mut s = hess[i][j];
                for p in 0..j {
                    s -= l[i][p] * l[j][p];
                }
                if i == j {
                    if !s.is_finite() || s <= 1e-15 {
                        return Err(CoreOpsError::SingularMatrix);
                    }
                    l[i][j] = libm::sqrt(s);
                } else {
                    l[i][j] = s / l[j][j];
                }
            }
        }
        let mut y = [0.0f64; M];
        for i in 0..M {
            let mut s = rhs[i];
            for j in 0..i {
                s -= l[i][j] * y[j];
            }
            y[i] = s / l[i][i];
        }
        let mut x = [0.0f64; M];
        for i in (0..M).rev() {
            let mut s = y[i];
            for j in (i + 1)..M {
                s -= l[j][i] * x[j];
            }
            x[i] = s / l[i][i];
        }
        Ok(x)
    }

    /// Project `prior` onto slack-regularized moment constraints `target`, writing result to `out`.
    pub fn project_into(
        &self,
        prior: &[f64; K],
        target: &[f64; M],
        out: &mut [f64; K],
    ) -> Result<[f64; M], CoreOpsError> {
        let mut p_sum = 0.0f64;
        for &pk in prior {
            if !pk.is_finite() || pk < 0.0 {
                return Err(CoreOpsError::InvalidConfig);
            }
            p_sum += pk;
        }
        if !p_sum.is_finite() || p_sum <= 0.0 {
            return Err(CoreOpsError::InvalidConfig);
        }
        for &tm in target {
            if !tm.is_finite() {
                return Err(CoreOpsError::InvalidConfig);
            }
        }

        let mut lam = [0.0f64; M];
        let mut trial_p = [0.0f64; K];
        let mut phi = self.eval_dual(prior, target, &lam, out)?;

        for _ in 0..self.max_iter {
            let mut mean = [0.0f64; M];
            for m in 0..M {
                let mut acc = 0.0f64;
                for k in 0..K {
                    acc += out[k] * self.features[m][k];
                }
                mean[m] = acc;
            }

            let mut grad = [0.0f64; M];
            let mut grad_norm_sq = 0.0f64;
            for m in 0..M {
                grad[m] = mean[m] - target[m] + self.eps_slack * lam[m];
                grad_norm_sq += grad[m] * grad[m];
            }
            if libm::sqrt(grad_norm_sq) <= self.tol {
                return Ok(lam);
            }

            let mut hess = [[0.0f64; M]; M];
            for i in 0..M {
                for j in i..M {
                    let mut cov = 0.0f64;
                    for k in 0..K {
                        cov += out[k]
                            * (self.features[i][k] - mean[i])
                            * (self.features[j][k] - mean[j]);
                    }
                    if i == j {
                        cov += self.eps_slack;
                    }
                    hess[i][j] = cov;
                    hess[j][i] = cov;
                }
            }

            let mut neg_grad = [0.0f64; M];
            for m in 0..M {
                neg_grad[m] = -grad[m];
            }
            let step = Self::solve_spd(&hess, &neg_grad)?;
            let mut dir_deriv = 0.0f64;
            for m in 0..M {
                dir_deriv += grad[m] * step[m];
            }

            // Armijo backtracking line search
            let mut alpha = 1.0f64;
            let mut accepted = false;
            for _ in 0..24 {
                let mut cand = [0.0f64; M];
                for m in 0..M {
                    cand[m] = lam[m] + alpha * step[m];
                }
                if let Ok(cand_phi) = self.eval_dual(prior, target, &cand, &mut trial_p) {
                    if cand_phi <= phi + 1e-4 * alpha * dir_deriv {
                        lam = cand;
                        *out = trial_p;
                        phi = cand_phi;
                        accepted = true;
                        break;
                    }
                }
                alpha *= 0.5;
            }
            if !accepted {
                return Err(CoreOpsError::NonConvergence);
            }
        }
        Err(CoreOpsError::NonConvergence)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_slack_maxent_iproj_accuracy_and_fail_closed() {
        let features = [[0.0, 1.0, 2.0, 3.0], [1.0, 0.0, 0.0, 1.0]];
        let proj = SlackMaxEntIProj::<4, 2>::new(features, 1e-3, 40, 1e-10).unwrap();
        let prior = [0.25, 0.25, 0.25, 0.25];
        let target = [1.9, 0.45];
        let mut out = [0.0f64; 4];
        let lam = proj.project_into(&prior, &target, &mut out).unwrap();

        let sum_p: f64 = out.iter().sum();
        assert!((sum_p - 1.0).abs() <= 1e-12);
        assert!(out.iter().all(|&p| p > 0.0 && p.is_finite()));

        // KKT optimality: E_p[f_m] - target_m + eps * lam_m == 0
        for m in 0..2 {
            let e_f: f64 = (0..4).map(|k| out[k] * features[m][k]).sum();
            let kkt = e_f - target[m] + 1e-3 * lam[m];
            assert!(kkt.abs() <= 1e-9);
        }

        // Fail-closed on NaN / invalid slack
        assert!(SlackMaxEntIProj::<4, 2>::new(features, 0.0, 40, 1e-10).is_err());
        let bad_target = [f64::NAN, 0.5];
        assert!(proj.project_into(&prior, &bad_target, &mut out).is_err());
    }
}
