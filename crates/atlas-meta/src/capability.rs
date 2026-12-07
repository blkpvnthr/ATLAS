//! M5.2 — Algorithm capability and resource estimation.
//!
//! Turns the descriptive algorithm registry into a *machine-readable* resource
//! model: given a workload's features, estimate qubits, ancillas, depth, gate
//! count, statevector memory, expected accuracy, and solution quality for each
//! candidate algorithm — and apply **hard compatibility constraints** (family
//! match + qubit budget) before any ranking.

use serde::{Deserialize, Serialize};

use atlas_algorithms::registry::{AlgorithmFamily, AlgorithmRegistry};
use atlas_twin::QuantumDigitalTwin;

use crate::characterize::{WorkloadClass, WorkloadFeatures};

/// Estimated resources for running an algorithm on a workload.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ResourceEstimate {
    /// Logical qubits (problem register).
    pub qubits: usize,
    /// Ancilla qubits.
    pub ancillas: usize,
    /// Estimated circuit depth.
    pub depth: usize,
    /// Estimated gate count.
    pub gate_count: usize,
    /// Statevector memory in bytes (`2^(qubits+ancillas)·16`).
    pub statevector_bytes: u64,
    /// Expected numerical accuracy proxy in [0,1] (1 = exact).
    pub expected_accuracy: f64,
    /// Expected solution-quality proxy in [0,1] (1 = optimal).
    pub expected_quality: f64,
}

/// Maps an algorithm family to the workload classes it is mathematically
/// compatible with.
fn family_matches(family: AlgorithmFamily, class: WorkloadClass) -> bool {
    use AlgorithmFamily as F;
    use WorkloadClass as C;
    matches!(
        (family, class),
        (F::CombinatorialOptimization, C::CombinatorialOptimization)
            | (
                F::CombinatorialOptimization,
                C::ConstrainedResourceAllocation
            )
            | (F::CombinatorialOptimization, C::GraphStructured)
            | (F::UnstructuredSearch, C::UnstructuredSearch)
            | (F::MinimumFinding, C::MinimumFinding)
            | (F::ProbabilityEstimation, C::ProbabilityEstimation)
            | (F::ProbabilityEstimation, C::Stochastic)
            | (F::SpectralTransform, C::SpectralTransform)
            | (F::EigenphaseEstimation, C::EigenphaseEstimation)
            | (F::GroundStateOptimization, C::GroundState)
    )
}

/// Estimates resources for `algorithm_id` on `features`.
///
/// Returns `None` if the algorithm is not registered.
#[must_use]
pub fn estimate(
    registry: &AlgorithmRegistry,
    algorithm_id: &str,
    features: &WorkloadFeatures,
) -> Option<ResourceEstimate> {
    let desc = registry.get(algorithm_id)?;
    let n = features.n_qubits_estimate.max(1);
    // Family-specific ancilla + depth/gate heuristics.
    let (ancillas, depth, gates, accuracy, quality) = match desc.family {
        AlgorithmFamily::UnstructuredSearch | AlgorithmFamily::MinimumFinding => {
            // ~sqrt(2^n) Grover iterations, MCZ uses n-2 ancillas.
            let iters = ((std::f64::consts::FRAC_PI_4) * (1u64 << n) as f64)
                .sqrt()
                .round() as usize;
            (
                n.saturating_sub(2),
                iters * (6 * n + 4),
                iters * (20 * n),
                1.0,
                0.9,
            )
        }
        AlgorithmFamily::ProbabilityEstimation => (n.saturating_sub(2), n * 8, n * 25, 0.97, 0.95),
        AlgorithmFamily::SpectralTransform => (0, n * n, n * (n + 1) / 2 + 3 * n, 1.0, 1.0),
        AlgorithmFamily::EigenphaseEstimation => (0, n * n + n, n * n, 0.98, 0.95),
        AlgorithmFamily::CombinatorialOptimization => {
            // Depth-2 QAOA by default.
            (0, 2 * (2 * n + 3), 2 * (4 * n), 1.0, 0.8)
        }
        AlgorithmFamily::GroundStateOptimization => (0, 3 * n, 3 * n * 2, 1.0, 0.95),
    };
    let total = n + ancillas;
    Some(ResourceEstimate {
        qubits: n,
        ancillas,
        depth,
        gate_count: gates,
        statevector_bytes: QuantumDigitalTwin::statevector_bytes(total),
        expected_accuracy: accuracy,
        expected_quality: quality,
    })
}

/// Returns true if `algorithm_id` is **hard-compatible** with `features` under a
/// qubit/memory budget: family must match the workload class and the estimated
/// statevector must fit `max_statevector_bytes`.
#[must_use]
pub fn compatible(
    registry: &AlgorithmRegistry,
    algorithm_id: &str,
    features: &WorkloadFeatures,
    max_statevector_bytes: u64,
) -> bool {
    let Some(desc) = registry.get(algorithm_id) else {
        return false;
    };
    if !family_matches(desc.family, features.class) {
        return false;
    }
    match estimate(registry, algorithm_id, features) {
        Some(e) => e.statevector_bytes <= max_statevector_bytes,
        None => false,
    }
}

/// All algorithm ids hard-compatible with `features` under the budget.
#[must_use]
pub fn compatible_algorithms(
    registry: &AlgorithmRegistry,
    features: &WorkloadFeatures,
    max_statevector_bytes: u64,
) -> Vec<String> {
    registry
        .entries
        .iter()
        .filter(|d| compatible(registry, &d.id, features, max_statevector_bytes))
        .map(|d| d.id.clone())
        .collect()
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

    #[test]
    fn only_matching_family_is_compatible() {
        let r = AlgorithmRegistry::standard();
        let f = features(WorkloadClass::GroundState, 4);
        let compat = compatible_algorithms(&r, &f, u64::MAX);
        assert!(compat.contains(&"vqe".to_string()));
        assert!(!compat.contains(&"grover".to_string()));
    }

    #[test]
    fn combinatorial_matches_resource_allocation() {
        let r = AlgorithmRegistry::standard();
        let f = features(WorkloadClass::ConstrainedResourceAllocation, 7);
        assert!(compatible(&r, "qaoa", &f, u64::MAX));
    }

    #[test]
    fn memory_budget_excludes_large_problems() {
        let r = AlgorithmRegistry::standard();
        // Grover with n=20 → ancillas push total to 38 qubits → enormous memory.
        let f = features(WorkloadClass::UnstructuredSearch, 20);
        assert!(!compatible(&r, "grover", &f, 256 * 1024 * 1024));
    }

    #[test]
    fn resource_estimate_scales_with_qubits() {
        let r = AlgorithmRegistry::standard();
        let small = estimate(&r, "qft", &features(WorkloadClass::SpectralTransform, 4)).unwrap();
        let large = estimate(&r, "qft", &features(WorkloadClass::SpectralTransform, 8)).unwrap();
        assert!(large.statevector_bytes > small.statevector_bytes);
        assert!(large.gate_count > small.gate_count);
    }
}
