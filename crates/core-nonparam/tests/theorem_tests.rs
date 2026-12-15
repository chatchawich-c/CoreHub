use core_nonparam::chatterjee::{asymmetric_orientation, azadkia_chatterjee_tn, chatterjee_xi};
use core_nonparam::eval_stats::{
    friedman_test, kendall_tau_b, mann_whitney_u_auc, mcnemar_test, nemenyi_cd, spearman_rho,
    wilcoxon_signed_rank,
};
use core_nonparam::pw_ad::{power_weighted_ad, runs_test};
use core_nonparam::rank_eprocess::RankEProcess;
use core_nonparam::theil_sen::{fast_theil_sen, spatial_median};
use core_nonparam::tridiag_ops::tridiag_kth_eigenvalue;

#[test]
fn test_chatterjee_monotone_invariance_and_asymmetry() {
    let n = 400;
    let x: Vec<f64> = (0..n)
        .map(|i| -1.0 + 2.0 * (i as f64) / (n as f64))
        .collect();
    let y: Vec<f64> = x.iter().map(|&v| v * v).collect();
    let gx: Vec<f64> = x.iter().map(|&v| v.sinh()).collect();
    let hy: Vec<f64> = y.iter().map(|&v| (v + 1.0).ln()).collect();

    let xi_xy = chatterjee_xi(&x, &y);
    let xi_gh = chatterjee_xi(&gx, &hy);
    assert!(
        (xi_xy - xi_gh).abs() < 1e-12,
        "Strict monotone invariance failed: {xi_xy} vs {xi_gh}"
    );

    let delta = asymmetric_orientation(&x, &y);
    assert!(
        delta > 0.65,
        "Expected Delta_xi ~ 0.75 for y=x^2, got {delta}"
    );

    // Conditional T_n(y, z | x) should be near 0 when y = x^2 and z is independent
    let z: Vec<f64> = (0..n).map(|i| ((i * 73) % n) as f64 / n as f64).collect();
    let tn = azadkia_chatterjee_tn(&y, &z, &[&x]);
    assert!(
        tn.abs() < 0.2,
        "Expected low conditional T_n for independent z, got {tn}"
    );
}

#[test]
fn test_fast_theil_sen_and_spatial_median_breakdown() {
    let mut x = Vec::new();
    let mut y = Vec::new();
    for i in 0..100 {
        let xi = i as f64;
        x.push(xi);
        // Inject 25% gross outliers
        if i % 4 == 0 {
            y.push(10000.0);
        } else {
            y.push(2.5 * xi + 3.0);
        }
    }
    let (slope, intercept) = fast_theil_sen(&x, &y);
    assert!((slope - 2.5).abs() < 0.1, "Theil-Sen slope failed: {slope}");
    assert!(
        (intercept - 3.0).abs() < 2.0,
        "Theil-Sen intercept failed: {intercept}"
    );

    let mut pts: Vec<Vec<f64>> = (0..30).map(|_| vec![1.0, 2.0]).collect();
    for _ in 0..10 {
        pts.push(vec![1000.0, -1000.0]);
    }
    let med = spatial_median(&pts, 100, 1e-6);
    assert!((med[0] - 1.0).abs() < 0.2 && (med[1] - 2.0).abs() < 0.2);
}

#[test]
fn test_rank_eprocess_null_vs_shift() {
    let mut ep_null = RankEProcess::new(16, 0.05, 0.5, 0.5, 0.5);
    let x = [0.0; 16];
    let y_same = [0.0; 16];
    for _ in 0..10 {
        let (alarm, _, _) = ep_null.update_block(&x, &y_same);
        assert!(!alarm, "False alarm on identical null blocks");
    }

    let mut ep_alt = RankEProcess::new(16, 0.05, 0.5, 0.5, 0.5);
    let x_base: Vec<f64> = (0..16).map(|i| i as f64 * 0.1).collect();
    let y_shift: Vec<f64> = (0..16).map(|i| i as f64 * 0.1 + 5.0).collect();
    let mut triggered = false;
    for _ in 0..5 {
        let (alarm, _, _) = ep_alt.update_block(&x_base, &y_shift);
        if alarm {
            triggered = true;
            break;
        }
    }
    assert!(
        triggered,
        "Expected RankEProcess to trigger under strong shift"
    );
}

#[test]
fn test_pw_ad_and_runs_and_tridiag() {
    let mask = [
        false, false, false, false, true, true, true, true, false, false, false, false,
    ];
    let (z, p, runs) = runs_test(&mask);
    assert_eq!(runs, 3);
    assert!(z < 0.0 && p < 0.5);

    let samples: Vec<f64> = (1..=50).map(|i| 3.0 + 9.0 * (i as f64 / 51.0)).collect();
    let a2 = power_weighted_ad(
        &samples,
        |v| ((v - 3.0) / 9.0).clamp(0.0, 1.0),
        |_| 1.0 / 9.0,
        3.0,
        12.0,
    );
    assert!(
        a2.is_finite() && (0.0..2.0).contains(&a2),
        "Unexpected A2_PW={a2}"
    );

    // 3x3 tridiagonal [2, 2, 2] with off-diag [-1, -1]: smallest eigenvalue = 2 - sqrt(2)
    let diag = [2.0, 2.0, 2.0];
    let off = [-1.0, -1.0];
    let lam0 = tridiag_kth_eigenvalue(&diag, &off, 0, 1e-10);
    assert!((lam0 - (2.0 - std::f64::consts::SQRT_2)).abs() < 1e-8);
}

#[test]
fn test_eval_stats_suite() {
    let scores = vec![
        vec![0.9, 0.8, 0.7],
        vec![0.92, 0.81, 0.65],
        vec![0.88, 0.79, 0.72],
    ];
    let (chi2, ranks) = friedman_test(&scores);
    assert!(chi2 > 5.0);
    assert!((ranks[0] - 1.0).abs() < 1e-9);
    assert!(nemenyi_cd(3, 3) > 0.0);

    let (_, auc, _) = mann_whitney_u_auc(&[0, 0, 1, 1], &[0.1, 0.2, 0.8, 0.9]);
    assert!((auc - 1.0).abs() < 1e-9);
    let (_, _, p_wil) = wilcoxon_signed_rank(
        &[10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    );
    assert!(p_wil < 0.05);
    let (chi_mc, _) = mcnemar_test(
        &[true, true, true, true, true],
        &[false, false, false, false, true],
    );
    assert!(chi_mc > 1.0);
    assert!((spearman_rho(&[1.0, 2.0, 3.0], &[10.0, 20.0, 30.0]) - 1.0).abs() < 1e-9);
    assert!((kendall_tau_b(&[1.0, 2.0, 3.0], &[10.0, 20.0, 30.0]) - 1.0).abs() < 1e-9);
}
