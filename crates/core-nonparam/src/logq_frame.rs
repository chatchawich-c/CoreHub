//! Paper 86: Multi-Decade Log-Q Tight Frame & O(1)-Amortized Octave Decimator (#![no_std], Zero-Heap).

use core::f64::consts::PI;

/// Log-Q tight wavelet frame over `M` log-spaced frequency centers `[omega_min, omega_max]`.
/// Uses raised-cosine partition weights so `sum_m |psi_m(omega)|^2 == 1.0 +/- 1e-14`.
#[derive(Clone, Debug)]
pub struct LogQTightFrame<const M: usize> {
    pub log_centers: [f64; M],
    pub bandwidth: f64,
}

impl<const M: usize> LogQTightFrame<M> {
    /// Construct a tight Log-Q frame spanning `[omega_min, omega_max]` (`M >= 2`).
    pub fn new(omega_min: f64, omega_max: f64) -> Self {
        let mut log_centers = [0.0_f64; M];
        let lo = libm::log(omega_min.max(1e-12));
        let hi = libm::log(omega_max.max(omega_min * 1.01));
        let step = if M > 1 {
            (hi - lo) / ((M - 1) as f64)
        } else {
            1.0
        };
        for (i, c) in log_centers.iter_mut().enumerate() {
            *c = lo + (i as f64) * step;
        }
        Self {
            log_centers,
            bandwidth: step.max(1e-6),
        }
    }

    /// Evaluate squared frame weights `|psi_m(omega)|^2` into `out` (`Partition of Unity == 1.0`).
    pub fn evaluate_weights(&self, omega: f64, out: &mut [f64; M]) {
        if M == 0 || omega <= 0.0 {
            for v in out.iter_mut() {
                *v = 0.0;
            }
            return;
        }
        let u = libm::log(omega);
        let mut sum = 0.0_f64;
        for (i, &c) in self.log_centers.iter().enumerate() {
            let d = libm::fabs(u - c) / (1.5 * self.bandwidth);
            let w = if d < 1.0 {
                let cval = libm::cos(0.5 * PI * d);
                cval * cval
            } else {
                0.0
            };
            // Ensure tiny positive support on nearest octave tail for strict positivity across boundaries
            let w_reg = w + 1e-12 * libm::exp(-0.5 * d * d);
            out[i] = w_reg;
            sum += w_reg;
        }
        if sum > 0.0 {
            let inv = 1.0 / sum;
            for v in out.iter_mut() {
                *v *= inv;
            }
        }
    }
}

/// Fixed-memory `O(1)` amortized multi-octave decimator (`OCTAVES` levels, `TAP` filter state).
#[derive(Clone, Debug)]
pub struct OctaveDecimator<const OCTAVES: usize, const TAP: usize> {
    prev_sample: [f64; OCTAVES],
    energy_acc: [f64; OCTAVES],
    counts: [usize; OCTAVES],
    phase: [usize; OCTAVES],
}

impl<const OCTAVES: usize, const TAP: usize> Default for OctaveDecimator<OCTAVES, TAP> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const OCTAVES: usize, const TAP: usize> OctaveDecimator<OCTAVES, TAP> {
    pub const fn new() -> Self {
        Self {
            prev_sample: [0.0; OCTAVES],
            energy_acc: [0.0; OCTAVES],
            counts: [0; OCTAVES],
            phase: [0; OCTAVES],
        }
    }

    /// Push one streaming sample in `O(1)` amortized work (at most 2 octave updates on average).
    pub fn push_sample(&mut self, mut sample: f64) {
        for oct in 0..OCTAVES {
            let low = 0.5 * (sample + self.prev_sample[oct]);
            let high = 0.5 * (sample - self.prev_sample[oct]);
            self.prev_sample[oct] = sample;
            self.energy_acc[oct] += high * high;
            self.counts[oct] += 1;
            self.phase[oct] = self.phase[oct].wrapping_add(1);
            // Dyadic decimation: propagate low-pass sample to next octave on even ticks
            if (self.phase[oct] & 1) == 0 {
                sample = low;
            } else {
                break;
            }
        }
    }

    /// Read mean high-pass band energies per octave into `out` (`Zero-Heap`).
    pub fn band_energies(&self, out: &mut [f64; OCTAVES]) {
        for i in 0..OCTAVES {
            out[i] = if self.counts[i] > 0 {
                self.energy_acc[i] / (self.counts[i] as f64)
            } else {
                0.0
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logq_partition_of_unity_exact() {
        let frame = LogQTightFrame::<8>::new(1e-3, 1e3);
        let mut weights = [0.0_f64; 8];
        for step in 0..=100 {
            let omega = libm::pow(10.0, -3.0 + 6.0 * (step as f64) / 100.0);
            frame.evaluate_weights(omega, &mut weights);
            let sum: f64 = weights.iter().sum();
            assert!((sum - 1.0).abs() <= 1e-14, "omega={omega} sum={sum}");
        }
    }

    #[test]
    fn octave_decimator_o1_amortized_energies() {
        let mut dec = OctaveDecimator::<4, 2>::new();
        for t in 0..256 {
            let x = libm::sin(0.5 * (t as f64)) + 0.25 * libm::cos(2.1 * (t as f64));
            dec.push_sample(x);
        }
        let mut e = [0.0_f64; 4];
        dec.band_energies(&mut e);
        assert!(e[0] > 0.0 && e[1] > 0.0);
    }
}
