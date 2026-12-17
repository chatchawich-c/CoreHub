// SPDX-License-Identifier: MIT OR Apache-2.0
//! Thermodynamic Entanglement & Hellinger Separability Sandwich Bounds (Paper 99).
//! Pure `#![no_std]` Zero-Heap arithmetic via `libm`.

/// Normalize non-negative distribution `p` onto unit Hellinger sphere `xi_i = sqrt(p_i / sum(p))`.
/// Returns total probability mass before normalization (`0.0` if degenerate).
pub fn hellinger_embedding(p: &[f64], out: &mut [f64]) -> f64 {
    let n = p.len().min(out.len());
    if n == 0 {
        return 0.0;
    }
    let mut mass = 0.0;
    for &v in &p[..n] {
        if v > 0.0 && v.is_finite() {
            mass += v;
        }
    }
    if mass <= 1e-15 {
        for slot in &mut out[..n] {
            *slot = 0.0;
        }
        return 0.0;
    }
    for i in 0..n {
        let val = p[i];
        out[i] = if val > 0.0 && val.is_finite() {
            libm::sqrt(val / mass)
        } else {
            0.0
        };
    }
    mass
}

/// Exact squared Hellinger distance `H^2(P_AB, P_A x P_B) = 1 - sum sqrt(P_AB * P_A * P_B)`
/// for a flat `rows x cols` joint contingency table `joint`, using `scratch` of length `>= rows + cols`.
pub fn joint_product_hellinger_s2(
    joint: &[f64],
    rows: usize,
    cols: usize,
    scratch: &mut [f64],
) -> f64 {
    if rows == 0 || cols == 0 || joint.len() < rows * cols || scratch.len() < rows + cols {
        return 0.0;
    }
    let (marg_r, rest) = scratch.split_at_mut(rows);
    let marg_c = &mut rest[..cols];
    for r in marg_r.iter_mut() {
        *r = 0.0;
    }
    for c in marg_c.iter_mut() {
        *c = 0.0;
    }
    let mut total = 0.0;
    for r in 0..rows {
        for c in 0..cols {
            let v = joint[r * cols + c].max(0.0);
            marg_r[r] += v;
            marg_c[c] += v;
            total += v;
        }
    }
    if total <= 1e-15 {
        return 0.0;
    }
    let mut bc = 0.0;
    for r in 0..rows {
        let pr = marg_r[r] / total;
        for c in 0..cols {
            let pc = marg_c[c] / total;
            let p_rc = joint[r * cols + c].max(0.0) / total;
            bc += libm::sqrt(p_rc * pr * pc);
        }
    }
    (1.0 - bc).clamp(0.0, 1.0)
}

/// Theorem 99.1 Hellinger-TV Separability Sandwich from overlap residual `s2 = 1 - BC(P_AB, P_A x P_B)`:
/// `s2 <= d_TV(P_AB, P_A x P_B) <= sqrt(s2 * (2 - s2))`.
#[inline]
pub fn hellinger_separable_sandwich(s2: f64) -> (f64, f64) {
    let s = s2.clamp(0.0, 1.0);
    let lower = s;
    let upper = libm::sqrt((s * (2.0 - s)).max(0.0));
    (lower, upper)
}

/// Theorem 99.2 Certified decoupling bias bound for bounded observable `|w| <= w_max`:
/// `|E_{P_AB}[w] - E_{P_A x P_B}[w]| <= 2 * w_max * sqrt(s2 * (2 - s2))`.
#[inline]
pub fn decoupling_bias_bound(w_max: f64, s2: f64) -> f64 {
    let (_, tv_upper) = hellinger_separable_sandwich(s2);
    2.0 * libm::fabs(w_max) * tv_upper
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
    fn test_thm99_hellinger_sandwich_and_decoupling_bound() {
        // Product distribution must yield exact s2 = 0 -> (0, 0)
        let pa = [0.2, 0.5, 0.3];
        let pb = [0.1, 0.4, 0.25, 0.25];
        let mut prod = [0.0f64; 12];
        for r in 0..3 {
            for c in 0..4 {
                prod[r * 4 + c] = pa[r] * pb[c];
            }
        }
        let mut scratch = [0.0f64; 7];
        let s2_prod = joint_product_hellinger_s2(&prod, 3, 4, &mut scratch);
        assert!(s2_prod < 1e-12);
        let (lo0, hi0) = hellinger_separable_sandwich(s2_prod);
        assert!(lo0 < 1e-12 && hi0 < 1e-6);

        // Monte Carlo verification over SEED = 42 random coupled tables & bounded observables
        let mut seed = 42u64;
        const R: usize = 4;
        const C: usize = 4;
        for _case in 0..64 {
            let mut joint = [0.0f64; R * C];
            let mut w_obs = [0.0f64; R * C];
            let mut sum_j = 0.0;
            let mut w_max = 0.0f64;
            for i in 0..(R * C) {
                joint[i] = 0.01 + lcg_next(&mut seed);
                sum_j += joint[i];
                w_obs[i] = (lcg_next(&mut seed) - 0.5) * 4.0;
                w_max = w_max.max(libm::fabs(w_obs[i]));
            }
            for x in &mut joint {
                *x /= sum_j;
            }
            let mut mr = [0.0f64; R];
            let mut mc = [0.0f64; C];
            for r in 0..R {
                for c in 0..C {
                    mr[r] += joint[r * C + c];
                    mc[c] += joint[r * C + c];
                }
            }
            let mut tv = 0.0;
            let mut e_joint = 0.0;
            let mut e_prod = 0.0;
            for r in 0..R {
                for c in 0..C {
                    let p_rc = joint[r * C + c];
                    let q_rc = mr[r] * mc[c];
                    tv += 0.5 * libm::fabs(p_rc - q_rc);
                    e_joint += p_rc * w_obs[r * C + c];
                    e_prod += q_rc * w_obs[r * C + c];
                }
            }
            let mut sc = [0.0f64; R + C];
            let s2 = joint_product_hellinger_s2(&joint, R, C, &mut sc);
            let (lo, hi) = hellinger_separable_sandwich(s2);
            assert!(lo <= tv + 1e-12 && tv <= hi + 1e-12);
            let bias = libm::fabs(e_joint - e_prod);
            let bound = decoupling_bias_bound(w_max, s2);
            assert!(
                bias <= bound + 1e-12,
                "Decoupling bound violated: bias={bias} > bound={bound}"
            );
        }

        // Hellinger sphere unit norm check
        let mut xi = [0.0f64; 3];
        hellinger_embedding(&pa, &mut xi);
        let norm2: f64 = xi.iter().map(|&v| v * v).sum();
        assert!(libm::fabs(norm2 - 1.0) < 1e-12);
    }
}
