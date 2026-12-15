//! Numerically stabilized special math primitives (#![no_std], Zero-Heap, f64).
//!
//! Includes `erfcx`, overflow-free `inv_mills_ratio` (`lambda(z) = phi(z)/Phi(z)` down to `z = -50`),
//! and stack `cholesky_small` / `cholesky_solve_small`.

use crate::CoreOpsError;
use core::f64::consts::{FRAC_2_SQRT_PI, PI, SQRT_2};

/// Scaled complementary error function `erfcx(x) = exp(x^2) * erfc(x)` for `x in R`.
/// Avoids `0.0 / 0.0` and `inf * 0.0` using continued fraction for `x >= 2.0`.
pub fn erfcx(x: f64) -> f64 {
    if !x.is_finite() {
        return if x.is_sign_negative() {
            f64::INFINITY
        } else {
            0.0
        };
    }
    if x < 0.0 {
        return 2.0 * libm::exp(x * x) - erfcx(-x);
    }
    if x < 2.0 {
        return libm::exp(x * x) * libm::erfc(x);
    }
    // Asymptotic Laplace continued fraction for x >= 2.0:
    // sqrt(pi) * erfcx(x) = 1 / (x + (1/2)/(x + 1/(x + (3/2)/(x + ...))))
    let mut b = x;
    let mut c = 1e30_f64;
    let mut d = 1.0 / b;
    let mut h = d;
    for k in 1..=32 {
        let a = 0.5 * (k as f64);
        b = x;
        d = b + a * d;
        if libm::fabs(d) < 1e-30 {
            d = 1e-30;
        }
        c = b + a / c;
        if libm::fabs(c) < 1e-30 {
            c = 1e-30;
        }
        d = 1.0 / d;
        let delta = d * c;
        h *= delta;
        if libm::fabs(delta - 1.0) < 1e-15 {
            break;
        }
    }
    h * (0.5 * FRAC_2_SQRT_PI)
}

/// Inverse Mills Ratio `lambda(z) = phi(z) / Phi(z)`.
/// Uses `sqrt(2 / pi) / erfcx(-z / sqrt(2))` and continued-fraction `erfcx` for `z < -5`
/// so values down to `z = -50` never produce `0.0 / 0.0 = NaN`.
pub fn inv_mills_ratio(z: f64) -> f64 {
    if !z.is_finite() {
        return if z.is_sign_negative() {
            f64::INFINITY
        } else {
            0.0
        };
    }
    let sqrt_2_over_pi = libm::sqrt(2.0 / PI);
    if z >= -5.0 {
        let x = -z / SQRT_2;
        let denom = erfcx(x);
        if denom <= 1e-300 {
            return -z;
        }
        return sqrt_2_over_pi / denom;
    }
    // For z < -5, x = -z / sqrt(2) > 3.53: Laplace continued fraction for sqrt(pi) * erfcx(x)
    // yields exact lambda(z) = sqrt(2 / pi) / erfcx(x) -> ~ -z - 1/z + 2/z^3
    let x = -z / SQRT_2;
    let denom = erfcx(x);
    if denom.is_finite() && denom > 1e-300 {
        sqrt_2_over_pi / denom
    } else {
        let inv_z = 1.0 / z;
        let inv_z3 = inv_z * inv_z * inv_z;
        -z - inv_z + 2.0 * inv_z3
    }
}

/// In-place Cholesky factorization `A = L L^T` for `n x n` SPD matrix stored row-major.
pub fn cholesky_small(a: &mut [f64], n: usize) -> Result<(), CoreOpsError> {
    if n == 0 || a.len() < n * n {
        return Err(CoreOpsError::InvalidDimension);
    }
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= a[i * n + k] * a[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-14 {
                    return Err(CoreOpsError::SingularMatrix);
                }
                a[i * n + j] = libm::sqrt(sum);
            } else {
                a[i * n + j] = sum / a[j * n + j];
            }
        }
    }
    Ok(())
}

/// Solve `(L L^T) x = rhs` in-place on `x` given factored lower-triangular `chol` (`n x n`).
pub fn cholesky_solve_small(
    chol: &[f64],
    rhs: &[f64],
    x: &mut [f64],
    n: usize,
) -> Result<(), CoreOpsError> {
    if n == 0 || chol.len() < n * n || rhs.len() < n || x.len() < n {
        return Err(CoreOpsError::InvalidDimension);
    }
    for i in 0..n {
        let mut sum = rhs[i];
        for j in 0..i {
            sum -= chol[i * n + j] * x[j];
        }
        x[i] = sum / chol[i * n + i];
    }
    for i in (0..n).rev() {
        let mut sum = x[i];
        for j in (i + 1)..n {
            sum -= chol[j * n + i] * x[j];
        }
        x[i] = sum / chol[i * n + i];
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_mills_ratio_stable_down_to_minus_50() {
        // Check z = 0: phi(0)/Phi(0) = sqrt(2/pi)
        let l0 = inv_mills_ratio(0.0);
        assert!((l0 - libm::sqrt(2.0 / PI)).abs() < 1e-12);

        // Check asymptotic regime z = -10, -25, -50: no NaN/Inf, matches -z - 1/z + 2/z^3
        for z in [-10.0_f64, -25.0, -50.0] {
            let val = inv_mills_ratio(z);
            assert!(val.is_finite(), "z={z} gave non-finite {val}");
            let asymp = -z - 1.0 / z + 2.0 / (z * z * z);
            assert!((val - asymp).abs() < 1e-4, "z={z} val={val} asymp={asymp}");
        }
    }
}
