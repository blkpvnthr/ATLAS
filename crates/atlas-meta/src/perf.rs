//! M5.4 — Stochastic computational performance inference.
//!
//! A Rust-native probabilistic performance model built on **statistically
//! interpretable** methods: online empirical moments (Welford), sample
//! variance, and normal-approximation confidence intervals. This is deliberately
//! *not* a black-box ML model — every prediction carries its sample count and
//! an explicit uncertainty interval, and small samples yield wide intervals.
//!
//! Bayesian note: the running mean with a normal-approximation CI is the
//! maximum-likelihood/conjugate-normal predictive under an uninformative prior;
//! we report it as such rather than claiming a learned model.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Online empirical statistic (Welford's algorithm).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct EmpiricalStat {
    /// Sample count.
    pub n: u64,
    /// Running mean.
    pub mean: f64,
    /// Sum of squared deviations (for variance).
    pub m2: f64,
    /// Minimum observed.
    pub min: f64,
    /// Maximum observed.
    pub max: f64,
}

impl EmpiricalStat {
    /// Updates with a new observation.
    pub fn update(&mut self, x: f64) {
        if self.n == 0 {
            self.min = x;
            self.max = x;
        } else {
            self.min = self.min.min(x);
            self.max = self.max.max(x);
        }
        self.n += 1;
        let delta = x - self.mean;
        self.mean += delta / self.n as f64;
        self.m2 += delta * (x - self.mean);
    }

    /// Unbiased sample variance (0 if fewer than 2 samples).
    #[must_use]
    pub fn variance(&self) -> f64 {
        if self.n < 2 {
            0.0
        } else {
            self.m2 / (self.n - 1) as f64
        }
    }

    /// Sample standard deviation.
    #[must_use]
    pub fn std(&self) -> f64 {
        self.variance().sqrt()
    }

    /// 95% confidence interval for the mean (normal approximation of the
    /// standard error). Wide when `n` is small.
    #[must_use]
    pub fn ci95(&self) -> (f64, f64) {
        if self.n == 0 {
            return (f64::NAN, f64::NAN);
        }
        let se = self.std() / (self.n as f64).sqrt();
        let half = 1.96 * se;
        (self.mean - half, self.mean + half)
    }
}

/// A prediction with uncertainty.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Prediction {
    /// Predicted mean.
    pub mean: f64,
    /// Standard deviation.
    pub std: f64,
    /// 95% CI.
    pub ci95: (f64, f64),
    /// Supporting sample count.
    pub n: u64,
}

/// Persistent, serde-serializable performance store keyed by
/// `(algorithm, backend, metric)`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PerformanceStore {
    stats: BTreeMap<String, EmpiricalStat>,
}

fn key(algorithm: &str, backend: &str, metric: &str) -> String {
    format!("{algorithm}|{backend}|{metric}")
}

impl PerformanceStore {
    /// New empty store.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a measurement.
    pub fn record(&mut self, algorithm: &str, backend: &str, metric: &str, value: f64) {
        self.stats
            .entry(key(algorithm, backend, metric))
            .or_default()
            .update(value);
    }

    /// Predicts a metric, or `None` if unseen.
    #[must_use]
    pub fn predict(&self, algorithm: &str, backend: &str, metric: &str) -> Option<Prediction> {
        self.stats
            .get(&key(algorithm, backend, metric))
            .filter(|s| s.n > 0)
            .map(|s| Prediction {
                mean: s.mean,
                std: s.std(),
                ci95: s.ci95(),
                n: s.n,
            })
    }

    /// Raw stat accessor.
    #[must_use]
    pub fn stat(&self, algorithm: &str, backend: &str, metric: &str) -> Option<&EmpiricalStat> {
        self.stats.get(&key(algorithm, backend, metric))
    }

    /// Calibration error: mean absolute difference between predicted means and a
    /// set of held-out observations `(algorithm, backend, metric, observed)`.
    /// Only entries with an existing prediction are scored.
    #[must_use]
    pub fn calibration_mae(&self, holdout: &[(String, String, String, f64)]) -> Option<f64> {
        let mut total = 0.0;
        let mut count = 0usize;
        for (a, b, m, obs) in holdout {
            if let Some(p) = self.predict(a, b, m) {
                total += (p.mean - obs).abs();
                count += 1;
            }
        }
        if count == 0 {
            None
        } else {
            Some(total / count as f64)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn welford_matches_batch_statistics() {
        let data = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
        let mut s = EmpiricalStat::default();
        for &x in &data {
            s.update(x);
        }
        assert_eq!(s.n, 8);
        assert!((s.mean - 5.0).abs() < 1e-12);
        // Unbiased sample variance of this dataset is 4.571428...
        assert!(
            (s.variance() - 32.0 / 7.0).abs() < 1e-9,
            "var={}",
            s.variance()
        );
        assert_eq!(s.min, 2.0);
        assert_eq!(s.max, 9.0);
    }

    #[test]
    fn ci_narrows_with_more_samples() {
        let mut few = EmpiricalStat::default();
        let mut many = EmpiricalStat::default();
        for i in 0..4 {
            few.update(10.0 + (i as f64 % 2.0));
        }
        for i in 0..400 {
            many.update(10.0 + (i as f64 % 2.0));
        }
        let (flo, fhi) = few.ci95();
        let (mlo, mhi) = many.ci95();
        assert!(
            (fhi - flo) > (mhi - mlo),
            "more samples should narrow the CI"
        );
    }

    #[test]
    fn store_predicts_and_calibrates() {
        let mut store = PerformanceStore::new();
        for _ in 0..10 {
            store.record("qaoa", "rust.statevector", "latency_ms", 2.0);
        }
        let p = store
            .predict("qaoa", "rust.statevector", "latency_ms")
            .unwrap();
        assert!((p.mean - 2.0).abs() < 1e-9);
        assert_eq!(p.n, 10);
        assert!(store.predict("qaoa", "qiskit.aer", "latency_ms").is_none());

        let mae = store
            .calibration_mae(&[(
                "qaoa".into(),
                "rust.statevector".into(),
                "latency_ms".into(),
                2.5,
            )])
            .unwrap();
        assert!((mae - 0.5).abs() < 1e-9);
    }

    #[test]
    fn store_round_trips_through_json() {
        let mut store = PerformanceStore::new();
        store.record("vqe", "rust.statevector", "error", 1e-6);
        let s = serde_json::to_string(&store).unwrap();
        let back: PerformanceStore = serde_json::from_str(&s).unwrap();
        assert_eq!(
            back.predict("vqe", "rust.statevector", "error").unwrap().n,
            1
        );
    }
}
