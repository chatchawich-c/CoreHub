//! Two-Stage Missing-Data Diagnostics (Runs Test) & Power-Weighted Anderson-Darling (A^2_PW).

/// Stage 1: Wald-Wolfowitz Runs Test for MCAR vs MNAR missingness on boolean mask (`true` = missing).
/// Returns `(z_runs, two_sided_pvalue, n_runs)`.
pub fn runs_test(missing_mask: &[bool]) -> (f64, f64, usize) {
    let n = missing_mask.len();
    if n < 4 {
        return (0.0, 1.0, 0);
    }
    let n1 = missing_mask.iter().filter(|&&b| b).count();
    let n0 = n - n1;
    if n0 == 0 || n1 == 0 {
        return (0.0, 1.0, 1);
    }
    let mut runs = 1usize;
    for i in 1..n {
        if missing_mask[i] != missing_mask[i - 1] {
            runs += 1;
        }
    }
    let nf = n as f64;
    let n0f = n0 as f64;
    let n1f = n1 as f64;
    let mu = 1.0 + (2.0 * n0f * n1f) / nf;
    let var = (2.0 * n0f * n1f * (2.0 * n0f * n1f - nf)) / (nf * nf * (nf - 1.0)).max(1e-12);
    let z = (runs as f64 - mu) / libm::sqrt(var).max(1e-12);
    let p = libm::erfc(libm::fabs(z) / core::f64::consts::SQRT_2).clamp(0.0, 1.0);
    (z, p, runs)
}

/// 8-point Gauss-Legendre nodes and weights on `[-1, 1]`.
#[cfg(feature = "std")]
const GL_NODES: [f64; 8] = [
    -0.9602898564975363,
    -0.7966664774136267,
    -0.525_532_409_916_329,
    -0.1834346424956498,
    0.1834346424956498,
    0.525_532_409_916_329,
    0.7966664774136267,
    0.9602898564975363,
];
#[cfg(feature = "std")]
const GL_WEIGHTS: [f64; 8] = [
    0.1012285362903763,
    0.2223810344533745,
    0.3137066458778873,
    0.362_683_783_378_362,
    0.362_683_783_378_362,
    0.3137066458778873,
    0.2223810344533745,
    0.1012285362903763,
];

/// Stage 2: Power-Weighted Anderson-Darling statistic `A^2_PW` over `[v_in, v_rated]`
/// using piecewise 8-point Gauss-Legendre quadrature.
#[cfg(feature = "std")]
pub fn power_weighted_ad<F, P>(
    samples: &[f64],
    cdf: F,
    power_deriv: P,
    v_in: f64,
    v_rated: f64,
) -> f64
where
    F: Fn(f64) -> f64,
    P: Fn(f64) -> f64,
{
    let n = samples.len();
    if n == 0 || v_rated <= v_in {
        return 0.0;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));

    let mut knots = Vec::with_capacity(n + 2);
    knots.push(v_in);
    for &v in &sorted {
        if v > v_in && v < v_rated {
            knots.push(v);
        }
    }
    knots.push(v_rated);

    let nf = n as f64;
    let mut integral = 0.0;
    let mut emp_idx = sorted.partition_point(|&v| v <= v_in);

    for seg in 0..(knots.len() - 1) {
        let a = knots[seg];
        let b = knots[seg + 1];
        while emp_idx < n && sorted[emp_idx] <= a {
            emp_idx += 1;
        }
        let f_n = (emp_idx as f64) / nf;
        if b - a <= 1e-12 {
            continue;
        }
        let half = 0.5 * (b - a);
        let mid = 0.5 * (a + b);
        let mut seg_sum = 0.0;
        for q in 0..8 {
            let v = mid + half * GL_NODES[q];
            let f0 = cdf(v).clamp(1e-12, 1.0 - 1e-12);
            let diff = f_n - f0;
            let integrand = (diff * diff) / (f0 * (1.0 - f0)) * power_deriv(v).max(0.0);
            seg_sum += GL_WEIGHTS[q] * integrand;
        }
        integral += half * seg_sum;
    }
    nf * integral
}
