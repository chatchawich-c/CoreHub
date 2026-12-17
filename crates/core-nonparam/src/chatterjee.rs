//! Scale-Free Asymmetric Rank Causal Discovery: Chatterjee's xi_n and Azadkia-Chatterjee T_n.

#[cfg(feature = "std")]
use std::vec;

use crate::heapsort_with;

/// Compute tie-corrected `r_i = #{j : v[j] <= v[i]}` and `l_i = #{j : v[j] >= v[i]}` in `O(n log n)` Zero-Heap.
/// `order`, `r`, `l` must all have length `>= v.len()`.
fn rank_le_ge_slice(v: &[f64], order: &mut [f64], r: &mut [f64], l: &mut [f64]) {
    let n = v.len();
    for (i, slot) in order[..n].iter_mut().enumerate() {
        *slot = i as f64;
    }
    heapsort_with(&mut order[..n], |&a, &b| {
        let ia = a as usize;
        let ib = b as usize;
        v[ia].total_cmp(&v[ib]).then_with(|| ia.cmp(&ib))
    });
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && libm::fabs(v[order[j] as usize] - v[order[i] as usize]) <= 1e-12 {
            j += 1;
        }
        let r_val = j as f64;
        let l_val = (n - i) as f64;
        for &ord_k in &order[i..j] {
            let idx = ord_k as usize;
            r[idx] = r_val;
            l[idx] = l_val;
        }
        i = j;
    }
}

/// Zero-Heap `#![no_std]` tie-corrected Chatterjee rank correlation `xi_n(x, y)` in `O(n log n)`.
/// Requires `scratch.len() >= 4 * min(x.len(), y.len())`. Returns `0.0` if inputs or scratch are too small.
pub fn chatterjee_xi_slice(x: &[f64], y: &[f64], scratch: &mut [f64]) -> f64 {
    let n = x.len().min(y.len());
    if n < 3 || scratch.len() < 4 * n {
        return 0.0;
    }
    let (order, rest) = scratch.split_at_mut(n);
    let (y_ord, rest) = rest.split_at_mut(n);
    let (r, rest) = rest.split_at_mut(n);
    let l = &mut rest[..n];

    for (i, slot) in order.iter_mut().enumerate() {
        *slot = i as f64;
    }
    heapsort_with(order, |&a, &b| {
        let ia = a as usize;
        let ib = b as usize;
        x[ia].total_cmp(&x[ib]).then_with(|| ia.cmp(&ib))
    });
    for i in 0..n {
        y_ord[i] = y[order[i] as usize];
    }
    rank_le_ge_slice(y_ord, order, r, l);

    let mut num = 0.0;
    for i in 0..(n - 1) {
        num += libm::fabs(r[i + 1] - r[i]);
    }
    let n_f = n as f64;
    let mut denom = 0.0;
    for &li in l.iter().take(n) {
        denom += li * (n_f - li);
    }
    if denom <= 1e-15 {
        return 0.0;
    }
    1.0 - (n_f * num) / (2.0 * denom)
}

/// Zero-Heap `#![no_std]` asymmetric causal orientation score `xi_n(x, y) - xi_n(y, x)`.
#[inline]
pub fn asymmetric_orientation_slice(x: &[f64], y: &[f64], scratch: &mut [f64]) -> f64 {
    chatterjee_xi_slice(x, y, scratch) - chatterjee_xi_slice(y, x, scratch)
}

/// Zero-Heap `#![no_std]` Azadkia-Chatterjee conditional dependence `T_n(y, x | z_cond)` in rank space.
/// Requires `scratch.len() >= (4 + z_cond.len()) * min(y.len(), x.len())`.
pub fn azadkia_chatterjee_tn_slice(
    y: &[f64],
    x: &[f64],
    z_cond: &[&[f64]],
    scratch: &mut [f64],
) -> f64 {
    let n = y.len().min(x.len());
    if n < 4 {
        return 0.0;
    }
    if z_cond.is_empty() {
        return chatterjee_xi_slice(x, y, scratch);
    }
    let k = z_cond.len();
    for z_col in z_cond {
        if z_col.len() < n {
            return 0.0;
        }
    }
    if scratch.len() < (4 + k) * n {
        return 0.0;
    }

    let (r_y, rest) = scratch.split_at_mut(n);
    let (r_x, rest) = rest.split_at_mut(n);
    let (order, rest) = rest.split_at_mut(n);
    let (l_tmp, r_z_flat) = rest.split_at_mut(n);

    rank_le_ge_slice(&y[..n], order, r_y, l_tmp);
    rank_le_ge_slice(&x[..n], order, r_x, l_tmp);
    for (col_idx, z_col) in z_cond.iter().enumerate() {
        let dst = &mut r_z_flat[col_idx * n..(col_idx + 1) * n];
        rank_le_ge_slice(&z_col[..n], order, dst, l_tmp);
    }

    let mut num = 0.0;
    let mut denom = 0.0;
    for i in 0..n {
        let mut best_m = usize::MAX;
        let mut best_m_dist = f64::INFINITY;
        let mut best_n = usize::MAX;
        let mut best_n_dist = f64::INFINITY;
        for j in 0..n {
            if i == j {
                continue;
            }
            let mut dz2 = 0.0;
            for col_idx in 0..k {
                let rz = &r_z_flat[col_idx * n..(col_idx + 1) * n];
                let d = rz[i] - rz[j];
                dz2 += d * d;
            }
            if dz2 < best_m_dist {
                best_m_dist = dz2;
                best_m = j;
            }
            let dx = r_x[i] - r_x[j];
            let dxz2 = dz2 + dx * dx;
            if dxz2 < best_n_dist {
                best_n_dist = dxz2;
                best_n = j;
            }
        }
        if best_m < n && best_n < n {
            let min_n = r_y[i].min(r_y[best_n]);
            let min_m = r_y[i].min(r_y[best_m]);
            num += min_n - min_m;
            denom += r_y[i] - min_m;
        }
    }
    if libm::fabs(denom) <= 0.005 * (n as f64) * (n as f64) {
        0.0
    } else {
        (num / denom).clamp(-1.0, 1.0)
    }
}

/// Compute Chatterjee's rank correlation `xi_n(x, y)` in O(n log n) with tie support.
/// Strictly invariant under any strictly increasing monotone transformation of `x` or `y`.
#[cfg(feature = "std")]
pub fn chatterjee_xi(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len().min(y.len());
    if n < 3 {
        return 0.0;
    }
    let mut scratch = vec![0.0; 4 * n];
    chatterjee_xi_slice(x, y, &mut scratch)
}

/// Asymmetric causal orientation score `Delta_xi(x -> y) = xi_n(x, y) - xi_n(y, x)`.
/// Positive values indicate `x -> y` is more functional than `y -> x`.
#[cfg(feature = "std")]
pub fn asymmetric_orientation(x: &[f64], y: &[f64]) -> f64 {
    chatterjee_xi(x, y) - chatterjee_xi(y, x)
}

/// Azadkia-Chatterjee conditional dependence `T_n(y, x | z)` in rank space.
/// `z` is a slice of conditioning vectors (each of length `n`).
#[cfg(feature = "std")]
pub fn azadkia_chatterjee_tn(y: &[f64], x: &[f64], z: &[&[f64]]) -> f64 {
    let n = y.len().min(x.len());
    if n < 4 {
        return 0.0;
    }
    let mut scratch = vec![0.0; (4 + z.len()) * n];
    azadkia_chatterjee_tn_slice(y, x, z, &mut scratch)
}
