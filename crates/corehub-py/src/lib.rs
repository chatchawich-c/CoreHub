use pyo3::prelude::*;

#[pyclass]
#[derive(Clone)]
struct RankEProcess {
    inner: core_nonparam::rank_eprocess::RankEProcess,
}

#[pymethods]
impl RankEProcess {
    #[new]
    #[pyo3(signature = (m=16, alpha=0.05, omega=0.5, kappa=0.5, gamma=0.5))]
    fn new(m: usize, alpha: f64, omega: f64, kappa: f64, gamma: f64) -> Self {
        Self {
            inner: core_nonparam::rank_eprocess::RankEProcess::new(m, alpha, omega, kappa, gamma),
        }
    }

    fn update_block(&mut self, x: Vec<f64>, y: Vec<f64>) -> (bool, f64, f64) {
        self.inner.update_block(&x, &y)
    }

    #[getter]
    fn wealth(&self) -> f64 {
        self.inner.wealth
    }

    #[getter]
    fn blocks_seen(&self) -> usize {
        self.inner.blocks_seen
    }
}

#[pyfunction]
fn chatterjee_xi(py: Python<'_>, x: Vec<f64>, y: Vec<f64>) -> f64 {
    py.allow_threads(|| core_nonparam::chatterjee::chatterjee_xi(&x, &y))
}

#[pyfunction]
fn asymmetric_orientation(py: Python<'_>, x: Vec<f64>, y: Vec<f64>) -> f64 {
    py.allow_threads(|| core_nonparam::chatterjee::asymmetric_orientation(&x, &y))
}

#[pyfunction]
fn azadkia_chatterjee_tn(py: Python<'_>, y: Vec<f64>, x: Vec<f64>, z: Vec<Vec<f64>>) -> f64 {
    py.allow_threads(|| {
        let z_refs: Vec<&[f64]> = z.iter().map(|c| c.as_slice()).collect();
        core_nonparam::chatterjee::azadkia_chatterjee_tn(&y, &x, &z_refs)
    })
}

#[pyfunction]
fn fast_theil_sen(py: Python<'_>, x: Vec<f64>, y: Vec<f64>) -> (f64, f64) {
    py.allow_threads(|| core_nonparam::theil_sen::fast_theil_sen(&x, &y))
}

#[pyfunction]
#[pyo3(signature = (points, max_iter=100, tol=1e-6))]
fn spatial_median(py: Python<'_>, points: Vec<Vec<f64>>, max_iter: usize, tol: f64) -> Vec<f64> {
    py.allow_threads(|| core_nonparam::theil_sen::spatial_median(&points, max_iter, tol))
}

#[pyfunction]
fn runs_test(py: Python<'_>, missing_mask: Vec<bool>) -> (f64, f64, usize) {
    py.allow_threads(|| core_nonparam::pw_ad::runs_test(&missing_mask))
}

#[pyfunction]
fn friedman_test(py: Python<'_>, scores: Vec<Vec<f64>>) -> (f64, Vec<f64>) {
    py.allow_threads(|| core_nonparam::eval_stats::friedman_test(&scores))
}

#[pyfunction]
fn nemenyi_cd(k: usize, n: usize) -> f64 {
    core_nonparam::eval_stats::nemenyi_cd(k, n)
}

#[pyfunction]
fn wilcoxon_signed_rank(py: Python<'_>, x: Vec<f64>, y: Vec<f64>) -> (f64, f64, f64) {
    py.allow_threads(|| core_nonparam::eval_stats::wilcoxon_signed_rank(&x, &y))
}

#[pyfunction]
fn mann_whitney_u_auc(py: Python<'_>, y_true: Vec<u8>, y_score: Vec<f64>) -> (f64, f64, f64) {
    py.allow_threads(|| core_nonparam::eval_stats::mann_whitney_u_auc(&y_true, &y_score))
}

#[pyfunction]
fn mcnemar_test(py: Python<'_>, a_correct: Vec<bool>, b_correct: Vec<bool>) -> (f64, f64) {
    py.allow_threads(|| core_nonparam::eval_stats::mcnemar_test(&a_correct, &b_correct))
}

#[pyfunction]
fn spearman_rho(py: Python<'_>, x: Vec<f64>, y: Vec<f64>) -> f64 {
    py.allow_threads(|| core_nonparam::eval_stats::spearman_rho(&x, &y))
}

#[pyfunction]
fn kendall_tau_b(py: Python<'_>, x: Vec<f64>, y: Vec<f64>) -> f64 {
    py.allow_threads(|| core_nonparam::eval_stats::kendall_tau_b(&x, &y))
}

#[pyfunction]
fn macro_f1_balanced_acc(
    py: Python<'_>,
    y_true: Vec<usize>,
    y_pred: Vec<usize>,
    n_classes: usize,
) -> (f64, f64) {
    py.allow_threads(|| {
        core_nonparam::eval_stats::macro_f1_balanced_acc(&y_true, &y_pred, n_classes)
    })
}

#[pymodule]
fn _nonparam(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RankEProcess>()?;
    m.add_function(wrap_pyfunction!(chatterjee_xi, m)?)?;
    m.add_function(wrap_pyfunction!(asymmetric_orientation, m)?)?;
    m.add_function(wrap_pyfunction!(azadkia_chatterjee_tn, m)?)?;
    m.add_function(wrap_pyfunction!(fast_theil_sen, m)?)?;
    m.add_function(wrap_pyfunction!(spatial_median, m)?)?;
    m.add_function(wrap_pyfunction!(runs_test, m)?)?;
    m.add_function(wrap_pyfunction!(friedman_test, m)?)?;
    m.add_function(wrap_pyfunction!(nemenyi_cd, m)?)?;
    m.add_function(wrap_pyfunction!(wilcoxon_signed_rank, m)?)?;
    m.add_function(wrap_pyfunction!(mann_whitney_u_auc, m)?)?;
    m.add_function(wrap_pyfunction!(mcnemar_test, m)?)?;
    m.add_function(wrap_pyfunction!(spearman_rho, m)?)?;
    m.add_function(wrap_pyfunction!(kendall_tau_b, m)?)?;
    m.add_function(wrap_pyfunction!(macro_f1_balanced_acc, m)?)?;
    Ok(())
}
