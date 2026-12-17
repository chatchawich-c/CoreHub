// SPDX-License-Identifier: MIT OR Apache-2.0
//! Tropical Arrhenius Envelope & `O(K log K)` Active Pathway Pruning (Paper 110).
//! Pure `#![no_std]` Zero-Heap arithmetic via `libm`.

use crate::CoreOpsError;

/// Exact Log-Sum-Exp Arrhenius log-rate `g(beta) = ln sum_k exp(log_a[k] - E[k] * beta)`
/// evaluated overflow-free by subtracting the maximum exponent (`g_trop`).
pub fn log_sum_exp_arrhenius(inv_temp: f64, log_prefactors: &[f64], energies: &[f64]) -> f64 {
    let k = log_prefactors.len().min(energies.len());
    if k == 0 {
        return f64::NEG_INFINITY;
    }
    let (m_max, _) = tropical_polynomial(inv_temp, log_prefactors, energies);
    if !m_max.is_finite() {
        return m_max;
    }
    let mut sum_exp = 0.0;
    for i in 0..k {
        let exponent = log_prefactors[i] - energies[i] * inv_temp;
        sum_exp += libm::exp(exponent - m_max);
    }
    m_max + libm::log(sum_exp)
}

/// Tropical Arrhenius polynomial `g_trop(beta) = max_k (log_a[k] - E[k] * beta)`.
/// Returns `(max_val, argmax_index)`.
pub fn tropical_polynomial(
    inv_temp: f64,
    log_prefactors: &[f64],
    energies: &[f64],
) -> (f64, usize) {
    let k = log_prefactors.len().min(energies.len());
    if k == 0 {
        return (f64::NEG_INFINITY, 0);
    }
    let mut best_val = log_prefactors[0] - energies[0] * inv_temp;
    let mut best_idx = 0usize;
    for i in 1..k {
        let v = log_prefactors[i] - energies[i] * inv_temp;
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    (best_val, best_idx)
}

fn heapsort_pathways(log_prefactors: &[f64], energies: &[f64], idx: &mut [usize]) {
    let n = idx.len();
    if n < 2 {
        return;
    }
    let mut start = n / 2;
    while start > 0 {
        start -= 1;
        sift_down_path(log_prefactors, energies, idx, start, n);
    }
    let mut end = n;
    while end > 1 {
        end -= 1;
        idx.swap(0, end);
        sift_down_path(log_prefactors, energies, idx, 0, end);
    }
}

fn cmp_pathway(log_a: &[f64], e: &[f64], a: usize, b: usize) -> core::cmp::Ordering {
    // Sort by slope m = -E ascending (i.e. E descending), then intercept log_a descending
    let sa = -e[a];
    let sb = -e[b];
    sa.total_cmp(&sb)
        .then_with(|| log_a[b].total_cmp(&log_a[a]))
        .then_with(|| a.cmp(&b))
}

fn sift_down_path(log_a: &[f64], e: &[f64], idx: &mut [usize], mut root: usize, end: usize) {
    loop {
        let left = 2 * root + 1;
        if left >= end {
            break;
        }
        let mut largest = root;
        if cmp_pathway(log_a, e, idx[left], idx[largest]) == core::cmp::Ordering::Greater {
            largest = left;
        }
        let right = left + 1;
        if right < end
            && cmp_pathway(log_a, e, idx[right], idx[largest]) == core::cmp::Ordering::Greater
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

/// Prune dominated Arrhenius pathways on the upper convex envelope in `O(K log K)` Zero-Heap.
/// Writes ordered non-dominated pathway indices into `out_active[..active_count]` (with slopes
/// strictly ascending, i.e., activation energies strictly descending) and returns `active_count`.
pub fn prune_active_pathways_envelope(
    log_prefactors: &[f64],
    energies: &[f64],
    out_active: &mut [usize],
) -> Result<usize, CoreOpsError> {
    let k = log_prefactors.len();
    if k == 0 || energies.len() != k {
        return Err(CoreOpsError::InvalidDimension);
    }
    if out_active.len() < k {
        return Err(CoreOpsError::BufferTooSmall);
    }
    for (i, slot) in out_active[..k].iter_mut().enumerate() {
        *slot = i;
    }
    heapsort_pathways(log_prefactors, energies, &mut out_active[..k]);

    let mut stack_len = 0usize;
    for pos in 0..k {
        let cur = out_active[pos];
        let m_cur = -energies[cur];
        let c_cur = log_prefactors[cur];
        // Skip duplicate parallel slope with strictly smaller or equal intercept
        if stack_len > 0 && libm::fabs(m_cur - (-energies[out_active[stack_len - 1]])) <= 1e-12 {
            continue;
        }
        while stack_len >= 2 {
            let i1 = out_active[stack_len - 2];
            let i2 = out_active[stack_len - 1];
            let m1 = -energies[i1];
            let c1 = log_prefactors[i1];
            let m2 = -energies[i2];
            let c2 = log_prefactors[i2];
            // Pop i2 iff switch(i1, i2) >= switch(i2, cur):
            // (c1 - c2)/(m2 - m1) >= (c2 - c_cur)/(m_cur - m2)
            let lhs = (c1 - c2) * (m_cur - m2);
            let rhs = (c2 - c_cur) * (m2 - m1);
            if lhs >= rhs - 1e-14 {
                stack_len -= 1;
            } else {
                break;
            }
        }
        out_active[stack_len] = cur;
        stack_len += 1;
    }
    Ok(stack_len)
}

/// Compute positive Arrhenius bend temperatures `T*_j = 1 / beta*_j = (E_a - E_b) / (log_a - log_b)`
/// between adjacent active hull pathways in `active_hull[..hull_len]`.
/// Returns number of bend temperatures written (`hull_len.saturating_sub(1)`).
pub fn bend_temperatures(
    log_prefactors: &[f64],
    energies: &[f64],
    active_hull: &[usize],
    out_bends: &mut [f64],
) -> usize {
    if active_hull.len() < 2 {
        return 0;
    }
    let m = (active_hull.len() - 1).min(out_bends.len());
    for j in 0..m {
        let prev = active_hull[j];
        let next = active_hull[j + 1];
        let beta_star =
            (log_prefactors[prev] - log_prefactors[next]) / (energies[prev] - energies[next]);
        out_bends[j] = if beta_star > 1e-15 {
            1.0 / beta_star
        } else {
            f64::INFINITY
        };
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_next(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((*state >> 11) as f64) / ((1u64 << 53) as f64)
    }

    #[test]
    fn test_thm110_tropical_sandwich_envelope_and_bend_temperatures() {
        // Explicit 3-pathway upper hull (indices 0, 1, 2) + 2 strictly dominated decoys (3, 4)
        let log_a = [6.0, 3.75, 0.5, 4.0, 1.0];
        let energies = [3.0, 1.5, 0.2, 2.25, 1.5];
        let mut active = [0usize; 5];
        let n_act = prune_active_pathways_envelope(&log_a, &energies, &mut active).unwrap();
        assert_eq!(n_act, 3, "Expected 3 upper-hull pathways, got {n_act}");
        assert_eq!(&active[..n_act], &[0, 1, 2]);

        let mut bends = [0.0f64; 4];
        let n_bends = bend_temperatures(&log_a, &energies, &active[..n_act], &mut bends);
        assert_eq!(n_bends, 2);
        // Switch 0 <-> 1: (6-3.75)/(3-1.5) = 1.5 -> T1* = 2/3
        // Switch 1 <-> 2: (3.75-0.5)/(1.5-0.2) = 2.5 -> T2* = 0.4
        assert!(libm::fabs(bends[0] - (1.0 / 1.5)) < 1e-12);
        assert!(libm::fabs(bends[1] - 0.4) < 1e-12);

        // Random K = 32 test: exact Maslov sandwich and hull vs brute-force equality
        let mut seed = 42u64;
        const K: usize = 32;
        let mut ra = [0.0f64; K];
        let mut re = [0.0f64; K];
        for i in 0..K {
            re[i] = 0.5 + 8.0 * lcg_next(&mut seed);
            ra[i] = -2.0 + 10.0 * lcg_next(&mut seed);
        }
        let mut hull = [0usize; K];
        let h_len = prune_active_pathways_envelope(&ra, &re, &mut hull).unwrap();
        assert!((1..=K).contains(&h_len));

        let ln_k = libm::log(K as f64);
        for step in 1..40 {
            let beta = 0.1 * (step as f64);
            let g = log_sum_exp_arrhenius(beta, &ra, &re);
            let (g_trop, _) = tropical_polynomial(beta, &ra, &re);
            // Sandwich Theorem: g_trop <= g <= g_trop + ln(K)
            assert!(
                g_trop <= g + 1e-12 && g <= g_trop + ln_k + 1e-12,
                "Tropical sandwich violated at beta={beta}: trop={g_trop}, g={g}, bound={}",
                g_trop + ln_k
            );
            // Hull maximum must match full O(K) tropical max identically
            let mut hull_max = f64::NEG_INFINITY;
            for &idx in &hull[..h_len] {
                let v = ra[idx] - re[idx] * beta;
                if v > hull_max {
                    hull_max = v;
                }
            }
            assert!(libm::fabs(hull_max - g_trop) < 1e-11);
        }
    }
}
