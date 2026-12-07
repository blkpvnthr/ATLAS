//! §15 — Comparative scientific experiment: adaptive vs fixed execution.
//!
//! Compares the adaptive meta-engine against fixed-backend baselines across a
//! set of workloads, measuring selection regret (vs best-in-hindsight) and
//! prediction calibration. Retains per-trial detail. Makes no advantage claim
//! beyond the measured numbers.

use serde::{Deserialize, Serialize};

use crate::characterize::WorkloadFeatures;
use crate::engine::{ExecutionObservation, Executor, MetaEngine};
use crate::strategy::{ExecutionStrategy, Weights};

/// Per-workload comparison record.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrialResult {
    /// Selected algorithm.
    pub algorithm: String,
    /// Selected backend.
    pub backend: String,
    /// Observed latency of the adaptive choice.
    pub adaptive_latency_ms: f64,
    /// Best observed latency over all feasible candidates (hindsight).
    pub best_latency_ms: f64,
    /// Selection regret in latency (adaptive − best; ≥ 0).
    pub latency_regret_ms: f64,
    /// Latency prediction error for the adaptive choice.
    pub latency_prediction_error: f64,
}

/// Aggregate comparison report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComparisonReport {
    /// Per-trial results.
    pub trials: Vec<TrialResult>,
    /// Mean selection regret (ms).
    pub mean_latency_regret_ms: f64,
    /// Mean prediction error (ms) — calibration.
    pub mean_prediction_error_ms: f64,
    /// Fraction of trials where adaptive matched the hindsight-best backend.
    pub selection_accuracy: f64,
}

/// Runs the adaptive engine over `workloads`, comparing each choice against the
/// best feasible candidate in hindsight (evaluated with the same executor).
///
/// `executor_factory` yields a fresh executor per evaluation so hindsight probing
/// does not pollute the engine's learned model with phantom runs.
pub fn compare_adaptive_vs_fixed<E, F>(
    workloads: &[WorkloadFeatures],
    available_backends: Vec<String>,
    weights: Weights,
    mut executor_factory: F,
) -> ComparisonReport
where
    E: Executor,
    F: FnMut() -> E,
{
    let mut eng = MetaEngine::new(available_backends);
    eng.weights = weights;

    let mut trials = Vec::new();
    for (seq, features) in workloads.iter().enumerate() {
        // Hindsight: observe every feasible candidate with a clean executor.
        let candidates = eng.candidates(features);
        let mut hindsight = candidates
            .iter()
            .filter(|c| c.hard_violation(&eng.constraints).is_none())
            .map(|c| {
                let mut ex = executor_factory();
                let obs = ex.execute(c, features);
                (c.clone(), obs)
            })
            .collect::<Vec<(ExecutionStrategy, ExecutionObservation)>>();
        hindsight.sort_by(|a, b| a.1.latency_ms.partial_cmp(&b.1.latency_ms).unwrap());
        let best_latency = hindsight
            .first()
            .map(|(_, o)| o.latency_ms)
            .unwrap_or(f64::NAN);

        // Adaptive decision (updates the model).
        let mut ex = executor_factory();
        let dec = eng.run_once(features, &mut ex, None, seq as u64);
        if let (Some(sel), Some(obs)) = (dec.outcome.selected.clone(), dec.observation) {
            trials.push(TrialResult {
                algorithm: sel.algorithm,
                backend: sel.backend,
                adaptive_latency_ms: obs.latency_ms,
                best_latency_ms: best_latency,
                latency_regret_ms: (obs.latency_ms - best_latency).max(0.0),
                latency_prediction_error: dec.latency_prediction_error.unwrap_or(0.0),
            });
        }
    }

    let n = trials.len().max(1) as f64;
    let mean_latency_regret_ms = trials.iter().map(|t| t.latency_regret_ms).sum::<f64>() / n;
    let mean_prediction_error_ms = trials
        .iter()
        .map(|t| t.latency_prediction_error)
        .sum::<f64>()
        / n;
    let selection_accuracy =
        trials.iter().filter(|t| t.latency_regret_ms < 1e-9).count() as f64 / n;

    ComparisonReport {
        trials,
        mean_latency_regret_ms,
        mean_prediction_error_ms,
        selection_accuracy,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::characterize::WorkloadClass;
    use crate::engine::ExecutionObservation;
    use crate::strategy::ExecutionStrategy;

    fn features(class: WorkloadClass, n: usize) -> WorkloadFeatures {
        WorkloadFeatures {
            class,
            dimensionality: n,
            num_constraints: 0,
            sparsity: 0.0,
            uncertainty: 0.0,
            precision_bits: 53,
            deadline_ms: None,
            n_qubits_estimate: n,
        }
    }

    struct BackendLatencyExecutor;
    impl Executor for BackendLatencyExecutor {
        fn execute(
            &mut self,
            s: &ExecutionStrategy,
            _f: &WorkloadFeatures,
        ) -> ExecutionObservation {
            // rust fastest, lightning mid, aer slowest — deterministic.
            let latency = match s.backend.as_str() {
                "rust.statevector" => 1.0,
                "pennylane.lightning_qubit" => 4.0,
                _ => 9.0,
            };
            ExecutionObservation {
                latency_ms: latency,
                statevector_bytes: s.statevector_bytes,
                error: 1e-9,
                feasible: true,
                accuracy: 1.0,
                success: true,
            }
        }
    }

    #[test]
    fn adaptive_converges_to_low_regret() {
        let workloads: Vec<_> = (0..12)
            .map(|i| features(WorkloadClass::GroundState, 3 + (i % 3)))
            .collect();
        let report = compare_adaptive_vs_fixed(
            &workloads,
            vec![
                "rust.statevector".into(),
                "qiskit.aer".into(),
                "pennylane.lightning_qubit".into(),
            ],
            Weights::default(),
            || BackendLatencyExecutor,
        );
        // After learning, selection accuracy should be high and regret low.
        assert!(
            report.selection_accuracy >= 0.5,
            "acc={}",
            report.selection_accuracy
        );
        assert!(
            report.mean_latency_regret_ms < 3.0,
            "regret={}",
            report.mean_latency_regret_ms
        );
    }
}
