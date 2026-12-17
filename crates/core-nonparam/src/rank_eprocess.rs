//! Always-Valid Joint Location-Scale Rank e-Processes (#![no_std], Zero-Heap).

/// Fixed-stack Rank e-Process monitor for block sizes `2*m <= 64`.
#[derive(Clone, Debug)]
pub struct RankEProcess {
    pub m: usize,
    pub alpha: f64,
    pub omega: f64,
    pub kappa: f64,
    pub gamma: f64,
    pub wealth: f64,
    pub blocks_seen: usize,
}

impl RankEProcess {
    pub const fn new(m: usize, alpha: f64, omega: f64, kappa: f64, gamma: f64) -> Self {
        Self {
            m,
            alpha,
            omega,
            kappa,
            gamma,
            wealth: 1.0,
            blocks_seen: 0,
        }
    }

    /// Process one paired block `(x, y)` of equal length `m <= 32` using zero heap allocation.
    /// Returns `(alarm_triggered, current_wealth, e_value)`.
    pub fn update_block(&mut self, x: &[f64], y: &[f64]) -> (bool, f64, f64) {
        let m = self.m.min(x.len()).min(y.len()).min(32);
        if m == 0 {
            return (false, self.wealth, 1.0);
        }
        let n = 2 * m;
        let mut vals = [0.0f64; 64];
        let mut is_y = [false; 64];
        let mut idx = [0usize; 64];
        for i in 0..m {
            vals[i] = x[i];
            is_y[i] = false;
            idx[i] = i;
            vals[m + i] = y[i];
            is_y[m + i] = true;
            idx[m + i] = m + i;
        }
        // Insertion sort on stack (O(n^2) is < 1 us for n <= 64, zero heap)
        for i in 1..n {
            let key_idx = idx[i];
            let key_val = vals[key_idx];
            let mut j = i;
            while j > 0 && vals[idx[j - 1]] > key_val {
                idx[j] = idx[j - 1];
                j -= 1;
            }
            idx[j] = key_idx;
        }

        // Check if all values are tied (zero variance -> no evidence against H0)
        if libm::fabs(vals[idx[n - 1]] - vals[idx[0]]) <= 1e-12 {
            self.blocks_seen += 1;
            return (
                self.wealth >= (1.0 / self.alpha.max(1e-12)),
                self.wealth,
                1.0,
            );
        }

        // Compute average ranks (handling ties) and joint Wilcoxon (W) + Ansari-Bradley (A)
        let mut ranks = [0.0f64; 64];
        let mut i = 0;
        while i < n {
            let mut j = i + 1;
            while j < n && libm::fabs(vals[idx[j]] - vals[idx[i]]) <= 1e-12 {
                j += 1;
            }
            let avg_rank = 0.5 * ((i + 1) as f64 + j as f64);
            for k in i..j {
                ranks[idx[k]] = avg_rank;
            }
            i = j;
        }

        let mut w_stat = 0.0;
        let mut a_stat = 0.0;
        let mid = m as f64 + 0.5;
        for k in 0..n {
            if is_y[k] {
                let r = ranks[k];
                w_stat += r;
                a_stat += mid - libm::fabs(r - mid);
            }
        }

        // Normal approximations for two-sided p-values under H0
        let n_f = n as f64;
        let m_f = m as f64;
        let mean_w = m_f * (n_f + 1.0) * 0.5;
        let std_w = libm::sqrt(m_f * m_f * (n_f + 1.0) / 12.0).max(1e-12);
        let z_w = libm::fabs(w_stat - mean_w) / std_w;
        let p_loc = libm::erfc(z_w / core::f64::consts::SQRT_2).clamp(1e-12, 1.0);

        let mean_a = m_f * (n_f + 2.0) * 0.25;
        let var_a =
            (m_f * m_f * (n_f + 2.0) * (n_f - 2.0) / (48.0 * (n_f - 1.0).max(1.0))).max(1e-12);
        let z_a = libm::fabs(a_stat - mean_a) / libm::sqrt(var_a);
        let p_scale = libm::erfc(z_a / core::f64::consts::SQRT_2).clamp(1e-12, 1.0);

        // Calibrator f_kappa(p) = kappa * p^(kappa - 1), E[f_kappa(U)] = 1 under H0
        let f_loc = self.kappa * libm::pow(p_loc, self.kappa - 1.0);
        let f_scale = self.kappa * libm::pow(p_scale, self.kappa - 1.0);
        let e_val = self.omega * f_loc + (1.0 - self.omega) * f_scale;

        self.wealth *= (1.0 - self.gamma) + self.gamma * e_val;
        self.blocks_seen += 1;
        let alarm = self.wealth >= (1.0 / self.alpha.max(1e-12));
        (alarm, self.wealth, e_val)
    }

    /// Compute per-round log-wealth increment `ln((1 - gamma) + gamma * e_val)` for CertifiedLogEProcess.
    #[inline]
    pub fn log_wealth_increment(&self, e_val: f64) -> f64 {
        let factor = ((1.0 - self.gamma) + self.gamma * e_val).max(1e-15);
        libm::log(factor)
    }
}
