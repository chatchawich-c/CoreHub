//! High-Breakdown Robust Estimators: Fast Theil-Sen (29.29% breakdown) & Spatial Median (50% breakdown).

fn median_sorted(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

pub fn median(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut v = vals.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    median_sorted(&v)
}

/// Theil-Sen robust linear regression `(slope, intercept)`.
/// Uses exact pairwise slopes for `n <= 256` and deterministic strided pairs for larger `n` to stay fast.
pub fn fast_theil_sen(x: &[f64], y: &[f64]) -> (f64, f64) {
    let n = x.len().min(y.len());
    if n < 2 {
        return (0.0, y.first().copied().unwrap_or(0.0));
    }
    let step = if n <= 256 { 1 } else { (n / 192).max(1) };
    let mut slopes = Vec::new();
    let mut i = 0;
    while i < n {
        let mut j = i + step;
        while j < n {
            let dx = x[j] - x[i];
            if dx.abs() > 1e-12 {
                slopes.push((y[j] - y[i]) / dx);
            }
            j += step;
        }
        i += step;
    }
    let slope = if slopes.is_empty() {
        0.0
    } else {
        slopes.sort_by(|a, b| a.total_cmp(b));
        median_sorted(&slopes)
    };
    let intercepts: Vec<f64> = (0..n).map(|k| y[k] - slope * x[k]).collect();
    let intercept = median(&intercepts);
    (slope, intercept)
}

/// Weiszfeld L1 Spatial Median for `d`-dimensional points (`50%` breakdown point).
pub fn spatial_median(points: &[Vec<f64>], max_iter: usize, tol: f64) -> Vec<f64> {
    if points.is_empty() {
        return Vec::new();
    }
    let d = points[0].len();
    let mut cur = vec![0.0; d];
    for c in 0..d {
        let col: Vec<f64> = points.iter().map(|p| p[c]).collect();
        cur[c] = median(&col);
    }
    for _ in 0..max_iter {
        let mut num = vec![0.0; d];
        let mut denom = 0.0;
        for p in points {
            let mut dist2 = 0.0;
            for c in 0..d {
                let diff = p[c] - cur[c];
                dist2 += diff * diff;
            }
            let dist = dist2.sqrt().max(1e-12);
            let w = 1.0 / dist;
            denom += w;
            for c in 0..d {
                num[c] += w * p[c];
            }
        }
        if denom <= 1e-15 {
            break;
        }
        let mut shift2 = 0.0;
        for c in 0..d {
            let next_c = num[c] / denom;
            let diff = next_c - cur[c];
            shift2 += diff * diff;
            cur[c] = next_c;
        }
        if shift2.sqrt() <= tol {
            break;
        }
    }
    cur
}
