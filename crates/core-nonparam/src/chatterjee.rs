//! Scale-Free Asymmetric Rank Causal Discovery: Chatterjee's xi_n and Azadkia-Chatterjee T_n.

/// Compute average/max ranks `r_i = #{j : v[j] <= v[i]}` and `l_i = #{j : v[j] >= v[i]}` in O(n log n).
fn rank_le_ge(v: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = v.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| v[a].total_cmp(&v[b]));
    let mut r = vec![0.0; n];
    let mut l = vec![0.0; n];
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && (v[order[j]] - v[order[i]]).abs() <= 1e-12 {
            j += 1;
        }
        let r_val = j as f64; // #{k : v[k] <= v[i]}
        let l_val = (n - i) as f64; // #{k : v[k] >= v[i]}
        for k in i..j {
            r[order[k]] = r_val;
            l[order[k]] = l_val;
        }
        i = j;
    }
    (r, l)
}

/// Compute Chatterjee's rank correlation `xi_n(x, y)` in O(n log n) with tie support.
/// Strictly invariant under any strictly increasing monotone transformation of `x` or `y`.
pub fn chatterjee_xi(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len().min(y.len());
    if n < 3 {
        return 0.0;
    }
    let mut order: Vec<usize> = (0..n).collect();
    // Deterministic tie-breaking by index
    order.sort_by(|&a, &b| x[a].total_cmp(&x[b]).then_with(|| a.cmp(&b)));
    let y_ord: Vec<f64> = order.iter().map(|&idx| y[idx]).collect();
    let (r, l) = rank_le_ge(&y_ord);

    let mut num = 0.0;
    for i in 0..(n - 1) {
        num += (r[i + 1] - r[i]).abs();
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

/// Asymmetric causal orientation score `Delta_xi(x -> y) = xi_n(x, y) - xi_n(y, x)`.
/// Positive values indicate `x -> y` is more functional than `y -> x`.
pub fn asymmetric_orientation(x: &[f64], y: &[f64]) -> f64 {
    chatterjee_xi(x, y) - chatterjee_xi(y, x)
}

/// Azadkia-Chatterjee conditional dependence `T_n(y, x | z)` in rank space.
/// `z` is a slice of conditioning vectors (each of length `n`).
pub fn azadkia_chatterjee_tn(y: &[f64], x: &[f64], z: &[&[f64]]) -> f64 {
    let n = y.len().min(x.len());
    if n < 4 {
        return 0.0;
    }
    if z.is_empty() {
        return chatterjee_xi(x, y);
    }
    let (r_y, _) = rank_le_ge(&y[..n]);
    let (r_x, _) = rank_le_ge(&x[..n]);
    let mut r_z: Vec<Vec<f64>> = Vec::with_capacity(z.len());
    for z_col in z {
        let (rz, _) = rank_le_ge(&z_col[..n]);
        r_z.push(rz);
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
            for rz in &r_z {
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
    if denom.abs() <= 0.005 * (n as f64) * (n as f64) {
        0.0
    } else {
        (num / denom).clamp(-1.0, 1.0)
    }
}
