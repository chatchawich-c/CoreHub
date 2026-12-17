//! Q1 Scientific Benchmarking & KPI Verification Suite (replacing scipy.stats).

fn average_ranks(vals: &[f64]) -> Vec<f64> {
    let n = vals.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| vals[a].total_cmp(&vals[b]));
    let mut ranks = vec![0.0; n];
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && libm::fabs(vals[order[j]] - vals[order[i]]) <= 1e-12 {
            j += 1;
        }
        let avg = 0.5 * ((i + 1) as f64 + j as f64);
        for k in i..j {
            ranks[order[k]] = avg;
        }
        i = j;
    }
    ranks
}

/// Friedman test across `N` datasets and `k` models (`scores[dataset][model]`, higher = better).
/// Returns `(chi2_f, avg_ranks)`.
pub fn friedman_test(scores: &[Vec<f64>]) -> (f64, Vec<f64>) {
    let n = scores.len();
    if n == 0 || scores[0].is_empty() {
        return (0.0, Vec::new());
    }
    let k = scores[0].len();
    let mut rank_sums = vec![0.0; k];
    for row in scores {
        // Rank descending (rank 1 = best)
        let neg: Vec<f64> = row.iter().map(|&v| -v).collect();
        let r = average_ranks(&neg);
        for j in 0..k {
            rank_sums[j] += r[j];
        }
    }
    let nf = n as f64;
    let kf = k as f64;
    let avg_ranks: Vec<f64> = rank_sums.iter().map(|&s| s / nf).collect();
    let mean_r = (kf + 1.0) * 0.5;
    let ss: f64 = avg_ranks.iter().map(|&r| (r - mean_r) * (r - mean_r)).sum();
    let chi2 = (12.0 * nf / (kf * (kf + 1.0))) * ss;
    (chi2, avg_ranks)
}

/// Nemenyi Critical Difference (`alpha = 0.05` approximation using q_alpha table for `k = 2..10`).
pub fn nemenyi_cd(k: usize, n: usize) -> f64 {
    const Q05: [f64; 11] = [
        0.0, 0.0, 1.960, 2.343, 2.569, 2.728, 2.850, 2.949, 3.031, 3.102, 3.164,
    ];
    if k < 2 || n == 0 {
        return 0.0;
    }
    let q = if k <= 10 {
        Q05[k]
    } else {
        3.164 + 0.05 * (k - 10) as f64
    };
    q * libm::sqrt((k * (k + 1)) as f64 / (6.0 * n as f64))
}

/// Wilcoxon signed-rank test (paired `x`, `y`). Returns `(w_stat, z_score, two_sided_p)`.
pub fn wilcoxon_signed_rank(x: &[f64], y: &[f64]) -> (f64, f64, f64) {
    let n = x.len().min(y.len());
    let mut diffs = Vec::new();
    let mut signs = Vec::new();
    for i in 0..n {
        let d = x[i] - y[i];
        let abs_d = libm::fabs(d);
        if abs_d > 1e-12 {
            diffs.push(abs_d);
            signs.push(if d > 0.0 { 1.0 } else { -1.0 });
        }
    }
    let m = diffs.len();
    if m == 0 {
        return (0.0, 0.0, 1.0);
    }
    let ranks = average_ranks(&diffs);
    let mut w_pos = 0.0;
    let mut w_neg = 0.0;
    for i in 0..m {
        if signs[i] > 0.0 {
            w_pos += ranks[i];
        } else {
            w_neg += ranks[i];
        }
    }
    let w = w_pos.min(w_neg);
    let mf = m as f64;
    let mu = mf * (mf + 1.0) * 0.25;
    let sigma = libm::sqrt(mf * (mf + 1.0) * (2.0 * mf + 1.0) / 24.0).max(1e-12);
    let z = (w - mu) / sigma;
    let p = libm::erfc(libm::fabs(z) / core::f64::consts::SQRT_2).clamp(0.0, 1.0);
    (w, z, p)
}

/// Mann-Whitney U test & Exact ROC-AUC (`y_true` in `{0, 1}`, `y_score`).
pub fn mann_whitney_u_auc(y_true: &[u8], y_score: &[f64]) -> (f64, f64, f64) {
    let n = y_true.len().min(y_score.len());
    let n_pos = y_true[..n].iter().filter(|&&y| y != 0).count();
    let n_neg = n - n_pos;
    if n_pos == 0 || n_neg == 0 {
        return (0.0, 0.5, 1.0);
    }
    let ranks = average_ranks(&y_score[..n]);
    let r_pos: f64 = (0..n).filter(|&i| y_true[i] != 0).map(|i| ranks[i]).sum();
    let u1 = r_pos - (n_pos * (n_pos + 1)) as f64 * 0.5;
    let auc = u1 / (n_pos * n_neg) as f64;
    let mu = (n_pos * n_neg) as f64 * 0.5;
    let sigma = libm::sqrt((n_pos * n_neg * (n + 1)) as f64 / 12.0).max(1e-12);
    let z = (u1 - mu) / sigma;
    let p = libm::erfc(libm::fabs(z) / core::f64::consts::SQRT_2).clamp(0.0, 1.0);
    (u1, auc, p)
}

/// McNemar's test on paired binary predictions (`b`: A right & B wrong, `c`: A wrong & B right).
/// Returns `(chi2, p_value)`.
pub fn mcnemar_test(a_correct: &[bool], b_correct: &[bool]) -> (f64, f64) {
    let n = a_correct.len().min(b_correct.len());
    let mut b = 0.0f64;
    let mut c = 0.0f64;
    for i in 0..n {
        match (a_correct[i], b_correct[i]) {
            (true, false) => b += 1.0,
            (false, true) => c += 1.0,
            _ => {}
        }
    }
    if b + c <= 1e-12 {
        return (0.0, 1.0);
    }
    let diff = libm::fabs(b - c) - 1.0;
    let chi2 = if diff > 0.0 {
        (diff * diff) / (b + c)
    } else {
        0.0
    };
    let p = libm::erfc(libm::sqrt(chi2 / 2.0)).clamp(0.0, 1.0);
    (chi2, p)
}

/// Spearman's rank correlation `rho`.
pub fn spearman_rho(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len().min(y.len());
    if n < 2 {
        return 0.0;
    }
    let rx = average_ranks(&x[..n]);
    let ry = average_ranks(&y[..n]);
    let mx: f64 = rx.iter().sum::<f64>() / n as f64;
    let my: f64 = ry.iter().sum::<f64>() / n as f64;
    let mut num = 0.0;
    let mut dx2 = 0.0;
    let mut dy2 = 0.0;
    for i in 0..n {
        let a = rx[i] - mx;
        let b = ry[i] - my;
        num += a * b;
        dx2 += a * a;
        dy2 += b * b;
    }
    let denom = libm::sqrt(dx2 * dy2);
    if denom <= 1e-15 {
        0.0
    } else {
        num / denom
    }
}

/// Kendall's tau-b rank correlation.
pub fn kendall_tau_b(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len().min(y.len());
    if n < 2 {
        return 0.0;
    }
    let mut c = 0.0f64;
    let mut d = 0.0f64;
    let mut tx = 0.0f64;
    let mut ty = 0.0f64;
    for i in 0..n {
        for j in (i + 1)..n {
            let sx = x[i] - x[j];
            let sy = y[i] - y[j];
            let ux = libm::fabs(sx) <= 1e-12;
            let uy = libm::fabs(sy) <= 1e-12;
            if ux && uy {
                continue;
            } else if ux {
                tx += 1.0;
            } else if uy {
                ty += 1.0;
            } else if sx * sy > 0.0 {
                c += 1.0;
            } else {
                d += 1.0;
            }
        }
    }
    let denom = libm::sqrt((c + d + tx) * (c + d + ty));
    if denom <= 1e-15 {
        0.0
    } else {
        (c - d) / denom
    }
}

/// Macro F1 and Balanced Accuracy for binary/multiclass labels.
pub fn macro_f1_balanced_acc(y_true: &[usize], y_pred: &[usize], n_classes: usize) -> (f64, f64) {
    let n = y_true.len().min(y_pred.len());
    if n == 0 || n_classes == 0 {
        return (0.0, 0.0);
    }
    let mut f1_sum = 0.0;
    let mut rec_sum = 0.0;
    let mut active = 0usize;
    for c in 0..n_classes {
        let mut tp = 0.0;
        let mut fp = 0.0;
        let mut fn_ = 0.0;
        for i in 0..n {
            match (y_true[i] == c, y_pred[i] == c) {
                (true, true) => tp += 1.0,
                (false, true) => fp += 1.0,
                (true, false) => fn_ += 1.0,
                (false, false) => {}
            }
        }
        if tp + fn_ > 0.0 {
            active += 1;
            let rec = tp / (tp + fn_);
            let prec = if tp + fp > 0.0 { tp / (tp + fp) } else { 0.0 };
            let f1 = if prec + rec > 0.0 {
                2.0 * prec * rec / (prec + rec)
            } else {
                0.0
            };
            rec_sum += rec;
            f1_sum += f1;
        }
    }
    if active == 0 {
        (0.0, 0.0)
    } else {
        (f1_sum / active as f64, rec_sum / active as f64)
    }
}
