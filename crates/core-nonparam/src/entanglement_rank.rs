//! Paper 90: Quantum Entanglement Rényi-2 Rank Floor & Matrix-Free Purity (#![no_std], Zero-Heap).

/// Compute matrix-free density purity `Tr(rho^2) = ||A^T A||_F^2 / (||A||_F^2)^2`
/// directly from row-major matrix `A` (`rows x cols`) without eigendecomposition.
pub fn matrix_free_purity(a_row_major: &[f64], rows: usize, cols: usize) -> f64 {
    if rows == 0 || cols == 0 || a_row_major.len() != rows * cols {
        return 1.0;
    }
    let mut frob2 = 0.0_f64;
    for &v in a_row_major {
        frob2 += v * v;
    }
    if frob2 <= 1e-30 {
        return 1.0;
    }

    // Tr((A A^T)^2) = sum_{i,j} (<a_i, a_j>)^2 without storing rows x rows matrix
    let mut tr_g2 = 0.0_f64;
    for i in 0..rows {
        let ri = &a_row_major[i * cols..(i + 1) * cols];
        for j in 0..rows {
            let rj = &a_row_major[j * cols..(j + 1) * cols];
            let mut dot = 0.0_f64;
            for c in 0..cols {
                dot += ri[c] * rj[c];
            }
            tr_g2 += dot * dot;
        }
    }
    (tr_g2 / (frob2 * frob2)).clamp(1.0 / (rows.min(cols) as f64), 1.0)
}

/// Paper 90 Rényi-2 lower bound on required rank: `k >= ceil((1 - eps_k^2)^2 * exp(S_2))`,
/// where `exp(S_2) = 1 / Tr(rho^2)`.
pub fn renyi2_rank_floor(purity: f64, eps_k: f64) -> usize {
    let p = purity.clamp(1e-12, 1.0);
    let e = eps_k.clamp(0.0, 0.999_999);
    let one_minus_e2 = 1.0 - e * e;
    let bound = (one_minus_e2 * one_minus_e2) / p;
    let floored = libm::ceil(bound - 1e-12) as usize;
    floored.max(1)
}

/// Von Neumann / Rényi-2 truncation error upper bound given Rényi-2 entropy `s_2` and rank `k`.
pub fn von_neumann_truncation_bound(s_2: f64, k: usize) -> f64 {
    if k == 0 {
        return 1.0;
    }
    let eff_rank = libm::exp(s_2.max(0.0));
    let ratio = ((k as f64) / eff_rank).clamp(0.0, 1.0);
    libm::sqrt((1.0 - ratio).max(0.0))
}

/// Frobenius coherence-observable gap: `1 - Tr(rho^2) = 1 - purity` (vanishes iff pure rank-1 state).
#[inline]
pub fn coherence_observable_gap(purity: f64) -> f64 {
    (1.0 - purity.clamp(0.0, 1.0)).max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renyi2_floor_verified_on_rank1_and_orthogonal_rank2() {
        // Rank-1 matrix => purity == 1.0 => floor == 1
        let r1 = [1.0_f64, 2.0, 2.0, 4.0];
        let p1 = matrix_free_purity(&r1, 2, 2);
        assert!((p1 - 1.0).abs() < 1e-12);
        assert_eq!(renyi2_rank_floor(p1, 0.1), 1);

        // Orthogonal equal-singular-value rank-2 => purity == 0.5 => exp(S_2) == 2.0
        let r2 = [1.0_f64, 0.0, 0.0, 1.0];
        let p2 = matrix_free_purity(&r2, 2, 2);
        assert!((p2 - 0.5).abs() < 1e-12);
        let s2 = -libm::log(p2);
        let k = renyi2_rank_floor(p2, 0.05);
        assert!((k as f64) >= (1.0 - 0.05 * 0.05_f64).powi(2) * libm::exp(s2));
        assert!(coherence_observable_gap(p2) > 0.49);
    }
}
