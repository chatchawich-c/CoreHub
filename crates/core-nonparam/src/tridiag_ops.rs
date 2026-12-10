//! Pure-Rust #![no_std] symmetric tridiagonal spectral primitives (Sturm bisection & inverse iteration).

/// Count eigenvalues of symmetric tridiagonal matrix `(diag, off)` strictly less than `x`.
pub fn sturm_count(diag: &[f64], off: &[f64], x: f64) -> usize {
    let n = diag.len();
    if n == 0 {
        return 0;
    }
    let mut count = 0usize;
    let mut d = diag[0] - x;
    if d < 0.0 {
        count += 1;
    }
    for i in 1..n {
        let e = off[i - 1];
        let denom = if libm::fabs(d) < 1e-15 { 1e-15 } else { d };
        d = (diag[i] - x) - (e * e) / denom;
        if d < 0.0 {
            count += 1;
        }
    }
    count
}

/// Compute Gershgorin lower and upper bounds `(lo, hi)` for symmetric tridiagonal matrix.
pub fn gershgorin_bounds(diag: &[f64], off: &[f64]) -> (f64, f64) {
    let n = diag.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for i in 0..n {
        let r_left = if i > 0 { libm::fabs(off[i - 1]) } else { 0.0 };
        let r_right = if i + 1 < n { libm::fabs(off[i]) } else { 0.0 };
        let r = r_left + r_right;
        if diag[i] - r < lo {
            lo = diag[i] - r;
        }
        if diag[i] + r > hi {
            hi = diag[i] + r;
        }
    }
    (lo, hi)
}

/// Compute the `k`-th smallest eigenvalue (`0`-indexed) via Sturm bisection (#![no_std], zero heap).
pub fn tridiag_kth_eigenvalue(diag: &[f64], off: &[f64], k: usize, tol: f64) -> f64 {
    let (mut lo, mut hi) = gershgorin_bounds(diag, off);
    lo -= 1e-9;
    hi += 1e-9;
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if sturm_count(diag, off, mid) <= k {
            lo = mid;
        } else {
            hi = mid;
        }
        if (hi - lo) <= tol {
            break;
        }
    }
    0.5 * (lo + hi)
}

/// Solve `(T - shift*I) x = b` using Thomas algorithm in-place with scratch arrays `c_scr`, `d_scr` (#![no_std]).
pub fn tridiag_shifted_solve(
    diag: &[f64],
    off: &[f64],
    shift: f64,
    rhs: &[f64],
    out: &mut [f64],
    c_scr: &mut [f64],
    d_scr: &mut [f64],
) {
    let n = diag.len();
    if n == 0 {
        return;
    }
    let mut denom = diag[0] - shift;
    if libm::fabs(denom) < 1e-14 {
        denom = if denom >= 0.0 { 1e-14 } else { -1e-14 };
    }
    c_scr[0] = if n > 1 { off[0] / denom } else { 0.0 };
    d_scr[0] = rhs[0] / denom;
    for i in 1..n {
        let a = off[i - 1];
        let mut m = (diag[i] - shift) - a * c_scr[i - 1];
        if libm::fabs(m) < 1e-14 {
            m = if m >= 0.0 { 1e-14 } else { -1e-14 };
        }
        c_scr[i] = if i + 1 < n { off[i] / m } else { 0.0 };
        d_scr[i] = (rhs[i] - a * d_scr[i - 1]) / m;
    }
    out[n - 1] = d_scr[n - 1];
    for i in (0..n - 1).rev() {
        out[i] = d_scr[i] - c_scr[i] * out[i + 1];
    }
}
