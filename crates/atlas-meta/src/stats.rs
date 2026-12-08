//! M5.1.3 — Statistical inference convergence.
//!
//! Extends the Welford moment estimator ([`crate::perf`]) with sample-retaining
//! estimators needed for heavy-tailed, outlier-prone latency distributions:
//! Student's-t confidence intervals, empirical quantiles, a deterministic
//! bootstrap CI, robust location/dispersion (median / MAD), and a simple
//! distribution-shift test. All interpretable; none claim reliability beyond the
//! retained sample.

use serde::{Deserialize, Serialize};

/// A bounded buffer of observations supporting robust + resampling statistics.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SampleSeries {
    /// Retained samples (most recent `cap`).
    pub samples: Vec<f64>,
    cap: usize,
}

/// Approximate two-sided 95% Student-t critical value for `df` degrees of
/// freedom (small-df table, falling back to the normal 1.96 for large df).
#[must_use]
pub fn t_crit_95(df: usize) -> f64 {
    // Table of t_{0.975, df}.
    const T: [f64; 30] = [
        12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160,
        2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056,
        2.052, 2.048, 2.045, 2.042,
    ];
    if df == 0 {
        f64::INFINITY
    } else if df <= 30 {
        T[df - 1]
    } else {
        1.96
    }
}

impl SampleSeries {
    /// New series retaining up to `cap` most-recent samples.
    #[must_use]
    pub fn new(cap: usize) -> Self {
        Self {
            samples: Vec::new(),
            cap: cap.max(1),
        }
    }

    /// Adds a sample (evicting the oldest beyond `cap`).
    pub fn push(&mut self, x: f64) {
        self.samples.push(x);
        if self.samples.len() > self.cap {
            self.samples.remove(0);
        }
    }

    /// Count.
    #[must_use]
    pub fn n(&self) -> usize {
        self.samples.len()
    }

    /// Mean.
    #[must_use]
    pub fn mean(&self) -> f64 {
        if self.samples.is_empty() {
            return f64::NAN;
        }
        self.samples.iter().sum::<f64>() / self.samples.len() as f64
    }

    /// Unbiased sample standard deviation.
    #[must_use]
    pub fn std(&self) -> f64 {
        let n = self.samples.len();
        if n < 2 {
            return 0.0;
        }
        let m = self.mean();
        (self.samples.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1) as f64).sqrt()
    }

    /// Student-t 95% confidence interval for the mean.
    #[must_use]
    pub fn t_ci95(&self) -> (f64, f64) {
        let n = self.samples.len();
        if n == 0 {
            return (f64::NAN, f64::NAN);
        }
        let m = self.mean();
        let se = self.std() / (n as f64).sqrt();
        let t = t_crit_95(n.saturating_sub(1));
        (m - t * se, m + t * se)
    }

    /// Empirical quantile (linear interpolation), `q ∈ [0,1]`.
    #[must_use]
    pub fn quantile(&self, q: f64) -> f64 {
        if self.samples.is_empty() {
            return f64::NAN;
        }
        let mut s = self.samples.clone();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let pos = q.clamp(0.0, 1.0) * (s.len() - 1) as f64;
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        if lo == hi {
            s[lo]
        } else {
            let frac = pos - lo as f64;
            s[lo] * (1.0 - frac) + s[hi] * frac
        }
    }

    /// Median.
    #[must_use]
    pub fn median(&self) -> f64 {
        self.quantile(0.5)
    }

    /// Median absolute deviation (robust dispersion), scaled to σ-consistency.
    #[must_use]
    pub fn mad(&self) -> f64 {
        if self.samples.is_empty() {
            return f64::NAN;
        }
        let med = self.median();
        let mut dev: Vec<f64> = self.samples.iter().map(|x| (x - med).abs()).collect();
        dev.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let m = {
            let n = dev.len();
            if n % 2 == 1 {
                dev[n / 2]
            } else {
                0.5 * (dev[n / 2 - 1] + dev[n / 2])
            }
        };
        1.4826 * m // consistency constant for normal data
    }

    /// Deterministic bootstrap 95% CI for the mean (fixed splitmix64 seed →
    /// reproducible). `resamples` bootstrap replicates.
    #[must_use]
    pub fn bootstrap_ci95(&self, resamples: usize, seed: u64) -> (f64, f64) {
        let n = self.samples.len();
        if n == 0 {
            return (f64::NAN, f64::NAN);
        }
        let mut state = seed;
        let mut next = || {
            // splitmix64
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let mut means = Vec::with_capacity(resamples.max(1));
        for _ in 0..resamples.max(1) {
            let mut acc = 0.0;
            for _ in 0..n {
                let idx = (next() % n as u64) as usize;
                acc += self.samples[idx];
            }
            means.push(acc / n as f64);
        }
        means.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let lo = means[(0.025 * (means.len() - 1) as f64).round() as usize];
        let hi = means[(0.975 * (means.len() - 1) as f64).round() as usize];
        (lo, hi)
    }

    /// Distribution-shift test: returns true if the mean of the most recent
    /// `window` samples differs from the earlier samples by more than `z`
    /// pooled standard errors (simple two-sample z-style heuristic).
    #[must_use]
    pub fn shift_detected(&self, window: usize, z: f64) -> bool {
        let n = self.samples.len();
        if n < window * 2 || window < 2 {
            return false;
        }
        let recent = &self.samples[n - window..];
        let earlier = &self.samples[..n - window];
        let mean = |s: &[f64]| s.iter().sum::<f64>() / s.len() as f64;
        let var = |s: &[f64], m: f64| {
            s.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (s.len() - 1).max(1) as f64
        };
        let (mr, me) = (mean(recent), mean(earlier));
        let se = (var(recent, mr) / recent.len() as f64 + var(earlier, me) / earlier.len() as f64)
            .sqrt();
        if se < 1e-12 {
            return (mr - me).abs() > 1e-9;
        }
        (mr - me).abs() / se > z
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantiles_and_median() {
        let mut s = SampleSeries::new(100);
        for x in [1.0, 2.0, 3.0, 4.0, 5.0] {
            s.push(x);
        }
        assert!((s.median() - 3.0).abs() < 1e-12);
        assert!((s.quantile(0.0) - 1.0).abs() < 1e-12);
        assert!((s.quantile(1.0) - 5.0).abs() < 1e-12);
        assert!((s.quantile(0.5) - 3.0).abs() < 1e-12);
    }

    #[test]
    fn robust_to_outliers() {
        // One huge outlier: median/MAD barely move; mean/std explode.
        let mut s = SampleSeries::new(100);
        for _ in 0..20 {
            s.push(10.0);
        }
        s.push(1_000_000.0);
        assert!((s.median() - 10.0).abs() < 1e-9, "median={}", s.median());
        assert!(s.mad() < 1.0, "mad={}", s.mad());
        assert!(s.mean() > 100.0, "mean should be dragged up by the outlier");
    }

    #[test]
    fn t_ci_wider_than_normal_for_small_samples() {
        assert!(t_crit_95(1) > 12.0);
        assert!(t_crit_95(4) > 2.7);
        assert!((t_crit_95(1000) - 1.96).abs() < 1e-9);
    }

    #[test]
    fn bootstrap_is_deterministic_and_brackets_mean() {
        let mut s = SampleSeries::new(100);
        for i in 0..50 {
            s.push(5.0 + (i as f64 % 3.0));
        }
        let a = s.bootstrap_ci95(500, 42);
        let b = s.bootstrap_ci95(500, 42);
        assert_eq!(a, b, "bootstrap must be deterministic for a fixed seed");
        assert!(
            a.0 <= s.mean() && s.mean() <= a.1,
            "CI should bracket the mean"
        );
    }

    #[test]
    fn detects_distribution_shift() {
        let mut s = SampleSeries::new(100);
        for _ in 0..20 {
            s.push(1.0);
        }
        for _ in 0..20 {
            s.push(100.0);
        }
        assert!(s.shift_detected(20, 3.0));
        let mut stable = SampleSeries::new(100);
        for i in 0..40 {
            stable.push(10.0 + (i as f64 % 2.0));
        }
        assert!(!stable.shift_detected(20, 3.0));
    }
}
