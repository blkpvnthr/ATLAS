//! M5.3 + M5.8 — Adaptive backend selection and the autonomous execution
//! feedback loop.
//!
//! The [`MetaEngine`] runs the complete runtime cycle: characterize → generate
//! candidate strategies (compatible algorithm × backend) → estimate resources →
//! predict performance with uncertainty → optimize (multi-objective, hard
//! constraints) → execute via a pluggable [`Executor`] → verify → compare
//! predicted vs observed → persist evidence → update the performance model →
//! improve subsequent decisions. Decisions are deterministic and replayable.

use serde::{Deserialize, Serialize};

use atlas_algorithms::registry::AlgorithmRegistry;

use crate::capability::{compatible_algorithms, estimate};
use crate::characterize::WorkloadFeatures;
use crate::memory::EvidenceStore;
use crate::perf::PerformanceStore;
use crate::strategy::{
    optimize, ExecutionStrategy, HardConstraints, Objectives, OptimizationOutcome, Weights,
};

/// Observed outcome of actually executing a strategy.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ExecutionObservation {
    /// Measured latency (ms).
    pub latency_ms: f64,
    /// Statevector bytes actually used.
    pub statevector_bytes: u64,
    /// Observed solution error (normalized, lower better).
    pub error: f64,
    /// Whether the result was feasible.
    pub feasible: bool,
    /// Observed accuracy proxy in [0,1].
    pub accuracy: f64,
    /// Whether execution succeeded (reliability signal).
    pub success: bool,
}

/// Executes a chosen strategy and returns genuine observations.
pub trait Executor {
    /// Execute and observe.
    fn execute(
        &mut self,
        strategy: &ExecutionStrategy,
        features: &WorkloadFeatures,
    ) -> ExecutionObservation;
}

/// A single adaptive decision + its outcome.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetaDecision {
    /// The optimization outcome (selected + rejected + Pareto + rationale).
    pub outcome: OptimizationOutcome,
    /// Observed execution (None if no strategy was selected).
    pub observation: Option<ExecutionObservation>,
    /// Predicted vs observed latency error (ms), if both available.
    pub latency_prediction_error: Option<f64>,
    /// Predicted vs observed solution-error difference, if both available.
    pub error_prediction_error: Option<f64>,
}

/// Normalizes a latency (ms) into `[0,1)` monotonically.
fn norm_latency(ms: f64) -> f64 {
    ms / (ms + 10.0)
}

/// Normalizes memory bytes via a log scale (40 bits ≈ 1 TiB → ~1.0).
fn norm_memory(bytes: u64) -> f64 {
    ((bytes.max(1) as f64).log2() / 40.0).clamp(0.0, 1.0)
}

/// The adaptive meta-optimization engine.
pub struct MetaEngine {
    /// Algorithm registry.
    pub registry: AlgorithmRegistry,
    /// Available backend ids.
    pub available_backends: Vec<String>,
    /// Performance model (updated online).
    pub perf: PerformanceStore,
    /// Objective weights.
    pub weights: Weights,
    /// Hard constraints.
    pub constraints: HardConstraints,
    /// Zero-cost financial policy (fail-closed; default $0.00).
    pub cost_policy: atlas_provider::CostPolicy,
    /// Provider catalog used for cost/authorization classification.
    pub providers: Vec<atlas_provider::Provider>,
}

impl MetaEngine {
    /// New engine with default weights/constraints and the zero-cost policy.
    #[must_use]
    pub fn new(available_backends: Vec<String>) -> Self {
        Self {
            registry: AlgorithmRegistry::standard(),
            available_backends,
            perf: PerformanceStore::new(),
            weights: Weights::default(),
            constraints: HardConstraints::default(),
            cost_policy: atlas_provider::CostPolicy::default(),
            providers: atlas_provider::standard_catalog(),
        }
    }

    /// Whether a backend is authorized under the cost policy. Fail-closed: an
    /// **unregistered** backend (not in the provider catalog) is rejected, as is
    /// any billable/physical/cloud/unknown-cost provider.
    #[must_use]
    pub fn backend_authorized(&self, backend_id: &str) -> bool {
        match self.providers.iter().find(|p| p.id == backend_id) {
            Some(p) => atlas_provider::authorize_execution(p, &self.cost_policy).is_ok(),
            None => false, // unregistered → rejected (fail-closed)
        }
    }

    /// Builds candidate strategies for `features`: each hard-compatible algorithm
    /// crossed with the backends it supports (∩ available), with predicted
    /// objectives from the capability model and the performance store.
    #[must_use]
    pub fn candidates(&self, features: &WorkloadFeatures) -> Vec<ExecutionStrategy> {
        let compat = compatible_algorithms(
            &self.registry,
            features,
            self.constraints.max_statevector_bytes,
        );
        let mut out = Vec::new();
        for algo_id in &compat {
            let Some(desc) = self.registry.get(algo_id) else {
                continue;
            };
            let Some(res) = estimate(&self.registry, algo_id, features) else {
                continue;
            };
            for backend in &desc.backend_compat {
                if !self.available_backends.iter().any(|b| b == backend) {
                    continue;
                }
                // Zero-cost authorization gate (M7.1.1): only policy-authorized,
                // registered backends are admitted as candidates — fail-closed.
                if !self.backend_authorized(backend) {
                    continue;
                }
                // Predicted latency: performance store if seen, else a capability
                // heuristic from gate count.
                let (pred_latency, latency_uncertainty) =
                    match self.perf.predict(algo_id, backend, "latency_ms") {
                        Some(p) => (p.mean, (p.std / (p.mean.abs() + 1e-9)).min(1.0)),
                        None => (res.gate_count as f64 * 0.001 + 0.05, 0.5), // unseen → uncertain
                    };
                let pred_error = match self.perf.predict(algo_id, backend, "error") {
                    Some(p) => p.mean,
                    None => 1.0 - res.expected_accuracy,
                };
                let diff = match desc.differentiability {
                    atlas_algorithms::registry::Differentiability::ParameterShift => {
                        "parameter_shift"
                    }
                    atlas_algorithms::registry::Differentiability::None => "none",
                };
                out.push(ExecutionStrategy {
                    formulation: format!("{:?}", features.class),
                    algorithm: algo_id.clone(),
                    backend: backend.clone(),
                    diff_method: diff.into(),
                    is_classical: false,
                    statevector_bytes: res.statevector_bytes,
                    predicted_latency_ms: pred_latency,
                    objectives: Objectives {
                        latency: norm_latency(pred_latency),
                        memory: norm_memory(res.statevector_bytes),
                        cost: norm_memory(res.statevector_bytes) * 0.5,
                        error: pred_error.clamp(0.0, 1.0),
                        infeasibility: 0.0,
                        unreliability: 0.0,
                        accuracy_shortfall: (1.0 - res.expected_accuracy).clamp(0.0, 1.0),
                        uncertainty: latency_uncertainty,
                    },
                });
            }
        }
        out
    }

    /// Runs one full adaptive cycle for `features`, executing the selected
    /// strategy via `executor`, persisting Bronze evidence, and updating the
    /// performance model.
    pub fn run_once<E: Executor>(
        &mut self,
        features: &WorkloadFeatures,
        executor: &mut E,
        evidence: Option<&EvidenceStore>,
        sequence: u64,
    ) -> MetaDecision {
        let candidates = self.candidates(features);
        let outcome = optimize(&candidates, &self.weights, &self.constraints);

        let mut observation = None;
        let mut latency_prediction_error = None;
        let mut error_prediction_error = None;

        if let Some(selected) = outcome.selected.clone() {
            let obs = executor.execute(&selected, features);
            observation = Some(obs);
            latency_prediction_error = Some((selected.predicted_latency_ms - obs.latency_ms).abs());
            error_prediction_error = Some((selected.objectives.error - obs.error).abs());

            // Persist Bronze evidence.
            if let Some(store) = evidence {
                let _ = store.record_bronze(
                    &format!("exec-{sequence}"),
                    "execution_trace",
                    sequence,
                    serde_json::json!({
                        "algorithm": selected.algorithm,
                        "backend": selected.backend,
                        "predicted_latency_ms": selected.predicted_latency_ms,
                        "observed_latency_ms": obs.latency_ms,
                        "error": obs.error,
                        "feasible": obs.feasible,
                        "success": obs.success,
                    }),
                );
            }

            // Update the online performance model (improves next decision).
            self.perf.record(
                &selected.algorithm,
                &selected.backend,
                "latency_ms",
                obs.latency_ms,
            );
            self.perf
                .record(&selected.algorithm, &selected.backend, "error", obs.error);
        }

        MetaDecision {
            outcome,
            observation,
            latency_prediction_error,
            error_prediction_error,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::characterize::WorkloadClass;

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

    /// Deterministic executor whose latency depends on the backend, so the
    /// engine can learn to prefer the faster one.
    struct FakeExecutor;
    impl Executor for FakeExecutor {
        fn execute(
            &mut self,
            s: &ExecutionStrategy,
            _f: &WorkloadFeatures,
        ) -> ExecutionObservation {
            let latency = if s.backend == "rust.statevector" {
                1.0
            } else {
                8.0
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
    fn engine_selects_compatible_algorithm_for_ground_state() {
        let mut eng = MetaEngine::new(vec!["rust.statevector".into(), "qiskit.aer".into()]);
        let dec = eng.run_once(
            &features(WorkloadClass::GroundState, 4),
            &mut FakeExecutor,
            None,
            0,
        );
        assert_eq!(dec.outcome.selected.unwrap().algorithm, "vqe");
    }

    #[test]
    fn engine_learns_faster_backend_over_time() {
        // VQE supports multiple backends; after observing latencies, the engine
        // should prefer the faster (rust.statevector) backend.
        let mut eng = MetaEngine::new(vec!["rust.statevector".into(), "qiskit.aer".into()]);
        let f = features(WorkloadClass::GroundState, 3);
        // Warm up both backends so predictions exist.
        for seq in 0..6 {
            eng.run_once(&f, &mut FakeExecutor, None, seq);
        }
        let dec = eng.run_once(&f, &mut FakeExecutor, None, 99);
        assert_eq!(dec.outcome.selected.unwrap().backend, "rust.statevector");
        // Prediction error should be small after learning.
        assert!(dec.latency_prediction_error.unwrap() < 1.0);
    }

    #[test]
    fn billable_and_unregistered_backends_are_never_admitted() {
        // Even if a billable / unregistered backend is listed as "available",
        // the cost-policy gate must exclude it from candidates (fail-closed).
        let mut eng = MetaEngine::new(vec![
            "rust.statevector".into(),
            "amazon.braket".into(),        // billable → rejected
            "dwave.leap".into(),           // billable → rejected
            "ibm.hardware".into(),         // physical → rejected
            "totally.unregistered".into(), // unregistered → rejected
        ]);
        // Allow every algorithm's backends to be considered.
        let cands = eng.candidates(&features(WorkloadClass::GroundState, 3));
        for c in &cands {
            assert!(
                eng.backend_authorized(&c.backend),
                "unauthorized backend admitted: {}",
                c.backend
            );
            assert_ne!(c.backend, "amazon.braket");
            assert_ne!(c.backend, "dwave.leap");
            assert_ne!(c.backend, "ibm.hardware");
            assert_ne!(c.backend, "totally.unregistered");
        }
        assert!(!eng.backend_authorized("amazon.braket"));
        assert!(!eng.backend_authorized("totally.unregistered"));
        assert!(eng.backend_authorized("rust.statevector"));
        // With paid execution still disabled, flipping allow_paid alone must NOT
        // authorize a disabled provider's physical/cloud kind.
        eng.cost_policy.allow_paid = true;
        assert!(
            !eng.backend_authorized("dwave.leap"),
            "physical must stay disabled"
        );
    }

    #[test]
    fn classical_recommended_yields_no_quantum_strategy() {
        let mut eng = MetaEngine::new(vec!["rust.statevector".into()]);
        let dec = eng.run_once(
            &features(WorkloadClass::ClassicalRecommended, 4),
            &mut FakeExecutor,
            None,
            0,
        );
        assert!(dec.outcome.selected.is_none());
    }
}
