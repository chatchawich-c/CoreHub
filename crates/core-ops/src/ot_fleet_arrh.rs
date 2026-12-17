// SPDX-License-Identifier: MIT OR Apache-2.0
//! Optimal Transport Fleet Scheduling & Wasserstein-2 Disparity Bounds (Paper 108).
//! Pure `#![no_std]` Zero-Heap `O(N log N)` quantile coupling via in-place heapsort.

use crate::CoreOpsError;

fn heapsort_indices_by_val(vals: &[f64], idx: &mut [usize]) {
    let n = idx.len();
    if n < 2 {
        return;
    }
    let mut start = n / 2;
    while start > 0 {
        start -= 1;
        sift_down_idx(vals, idx, start, n);
    }
    let mut end = n;
    while end > 1 {
        end -= 1;
        idx.swap(0, end);
        sift_down_idx(vals, idx, 0, end);
    }
}

fn sift_down_idx(vals: &[f64], idx: &mut [usize], mut root: usize, end: usize) {
    loop {
        let left = 2 * root + 1;
        if left >= end {
            break;
        }
        let mut largest = root;
        if vals[idx[left]].total_cmp(&vals[idx[largest]]) == core::cmp::Ordering::Greater {
            largest = left;
        }
        let right = left + 1;
        if right < end
            && vals[idx[right]].total_cmp(&vals[idx[largest]]) == core::cmp::Ordering::Greater
        {
            largest = right;
        }
        if largest == root {
            break;
        }
        idx.swap(root, largest);
        root = largest;
    }
}

/// Exact 1D empirical Wasserstein-2 distance `W_2(a, b)` via monotone quantile sorting.
/// Requires `scratch.len() >= 2 * a.len()` with `a.len() == b.len() > 0`.
pub fn w2_empirical_1d(a: &[f64], b: &[f64], scratch: &mut [f64]) -> Result<f64, CoreOpsError> {
    let n = a.len();
    if n == 0 || b.len() != n {
        return Err(CoreOpsError::InvalidDimension);
    }
    if scratch.len() < 2 * n {
        return Err(CoreOpsError::BufferTooSmall);
    }
    let (sa, rest) = scratch.split_at_mut(n);
    let sb = &mut rest[..n];
    sa.copy_from_slice(a);
    sb.copy_from_slice(b);

    // Heapsort both value slices directly
    heapsort_f64_slice(sa);
    heapsort_f64_slice(sb);

    let mut sum_sq = 0.0;
    for i in 0..n {
        let d = sa[i] - sb[i];
        sum_sq += d * d;
    }
    Ok(libm::sqrt(sum_sq / (n as f64)))
}

fn heapsort_f64_slice(arr: &mut [f64]) {
    let n = arr.len();
    if n < 2 {
        return;
    }
    let mut start = n / 2;
    while start > 0 {
        start -= 1;
        sift_down_f64(arr, start, n);
    }
    let mut end = n;
    while end > 1 {
        end -= 1;
        arr.swap(0, end);
        sift_down_f64(arr, 0, end);
    }
}

fn sift_down_f64(arr: &mut [f64], mut root: usize, end: usize) {
    loop {
        let left = 2 * root + 1;
        if left >= end {
            break;
        }
        let mut largest = root;
        if arr[left].total_cmp(&arr[largest]) == core::cmp::Ordering::Greater {
            largest = left;
        }
        let right = left + 1;
        if right < end && arr[right].total_cmp(&arr[largest]) == core::cmp::Ordering::Greater {
            largest = right;
        }
        if largest == root {
            break;
        }
        arr.swap(root, largest);
        root = largest;
    }
}

/// Paper 108 Wasserstein-2 Fleet Disparity Bound:
/// Returns `(w2_dist, disparity_upper_bound = lipschitz_const * w2_dist)` bounding
/// `|E_a[phi] - E_b[phi]| <= Lip(phi) * W_1(a, b) <= Lip(phi) * W_2(a, b)`.
pub fn w2_fleet_disparity_bound(
    rates_a: &[f64],
    rates_b: &[f64],
    lipschitz_const: f64,
    scratch: &mut [f64],
) -> Result<(f64, f64), CoreOpsError> {
    if lipschitz_const < 0.0 || !lipschitz_const.is_finite() {
        return Err(CoreOpsError::InvalidConfig);
    }
    let w2 = w2_empirical_1d(rates_a, rates_b, scratch)?;
    Ok((w2, lipschitz_const * w2))
}

/// `O(N log N)` optimal monotone quantile assignment `out_assign_idx[i] = j` minimizing
/// total quadratic mismatch `sum_i (demands[i] - capacities[pi(i)])^2`.
/// `idx_scratch` must have length `>= 2 * n`. Returns optimal `W_2` transport cost.
pub fn monotone_quantile_schedule(
    demands: &[f64],
    capacities: &[f64],
    out_assign_idx: &mut [usize],
    idx_scratch: &mut [usize],
) -> Result<f64, CoreOpsError> {
    let n = demands.len();
    if n == 0 || capacities.len() != n || out_assign_idx.len() < n {
        return Err(CoreOpsError::InvalidDimension);
    }
    if idx_scratch.len() < 2 * n {
        return Err(CoreOpsError::BufferTooSmall);
    }
    let (d_ord, rest) = idx_scratch.split_at_mut(n);
    let c_ord = &mut rest[..n];
    for i in 0..n {
        d_ord[i] = i;
        c_ord[i] = i;
    }
    heapsort_indices_by_val(demands, d_ord);
    heapsort_indices_by_val(capacities, c_ord);

    let mut sum_sq = 0.0;
    for r in 0..n {
        let di = d_ord[r];
        let ci = c_ord[r];
        out_assign_idx[di] = ci;
        let diff = demands[di] - capacities[ci];
        sum_sq += diff * diff;
    }
    Ok(libm::sqrt(sum_sq / (n as f64)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn next_perm(p: &mut [usize]) -> bool {
        let n = p.len();
        if n < 2 {
            return false;
        }
        let mut i = n - 2;
        while p[i] >= p[i + 1] {
            if i == 0 {
                return false;
            }
            i -= 1;
        }
        let mut j = n - 1;
        while p[j] <= p[i] {
            j -= 1;
        }
        p.swap(i, j);
        p[i + 1..].reverse();
        true
    }

    #[test]
    fn test_monotone_quantile_matches_brute_force_n7_and_w2_bound() {
        const N: usize = 7;
        let demands = [3.4, 0.8, 5.1, 2.2, 4.9, 1.3, 6.0];
        let capacities = [4.0, 1.0, 5.8, 2.5, 0.5, 4.7, 2.0];
        let mut assign = [0usize; N];
        let mut idx_scratch = [0usize; 2 * N];

        let w2_opt =
            monotone_quantile_schedule(&demands, &capacities, &mut assign, &mut idx_scratch)
                .unwrap();

        // Check assign is a bijection and verify exact objective match
        let mut seen = [false; N];
        let mut opt_sq = 0.0;
        for i in 0..N {
            let j = assign[i];
            assert!(!seen[j]);
            seen[j] = true;
            let d = demands[i] - capacities[j];
            opt_sq += d * d;
        }
        let w2_from_assign = libm::sqrt(opt_sq / (N as f64));
        assert!(libm::fabs(w2_opt - w2_from_assign) < 1e-12);

        // Brute-force all 7! = 5040 permutations
        let mut perm = [0usize, 1, 2, 3, 4, 5, 6];
        let mut min_sq = f64::INFINITY;
        loop {
            let mut sq = 0.0;
            for i in 0..N {
                let d = demands[i] - capacities[perm[i]];
                sq += d * d;
            }
            if sq < min_sq {
                min_sq = sq;
            }
            if !next_perm(&mut perm) {
                break;
            }
        }
        let w2_bf = libm::sqrt(min_sq / (N as f64));
        assert!(
            libm::fabs(w2_opt - w2_bf) < 1e-12,
            "O(N log N) schedule {w2_opt} != brute-force min {w2_bf}"
        );

        // Check W2 fleet disparity bound against Lipschitz test function phi(x) = 0.5 * x - 0.1 * sin(x)
        // |phi'(x)| <= 0.5 + 0.1 = 0.6
        let lip = 0.6;
        let mut sc = [0.0f64; 2 * N];
        let (w2_b, gap_bound) =
            w2_fleet_disparity_bound(&demands, &capacities, lip, &mut sc).unwrap();
        assert!(libm::fabs(w2_b - w2_opt) < 1e-12);
        let phi = |x: f64| 0.5 * x - 0.1 * libm::sin(x);
        let mean_d: f64 = demands.iter().map(|&v| phi(v)).sum::<f64>() / (N as f64);
        let mean_c: f64 = capacities.iter().map(|&v| phi(v)).sum::<f64>() / (N as f64);
        assert!(libm::fabs(mean_d - mean_c) <= gap_bound + 1e-12);
    }
}
