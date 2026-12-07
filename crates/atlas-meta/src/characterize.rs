//! M5.1 — Unified workload characterization.
//!
//! Extracts mathematical structure, constraints, sparsity, dimensionality,
//! uncertainty, precision, resource, and deadline features from a workload, and
//! classifies it. Crucially, it distinguishes genuinely quantum-compatible
//! workloads from those better served classically — ATLAS does not fabricate
//! quantum applicability.

use serde::{Deserialize, Serialize};

/// The characterized class of a workload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkloadClass {
    /// QUBO/Ising combinatorial optimization.
    CombinatorialOptimization,
    /// Constrained resource allocation (knapsack-like).
    ConstrainedResourceAllocation,
    /// Unstructured search.
    UnstructuredSearch,
    /// Minimum finding over an oracle.
    MinimumFinding,
    /// Probability / amplitude estimation.
    ProbabilityEstimation,
    /// Spectral transformation.
    SpectralTransform,
    /// Eigenphase estimation.
    EigenphaseEstimation,
    /// Hamiltonian ground-state optimization.
    GroundState,
    /// Graph-structured problem.
    GraphStructured,
    /// Stochastic computational workload.
    Stochastic,
    /// Better served classically — no quantum execution justified.
    ClassicalRecommended,
}

/// Extracted workload features.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WorkloadFeatures {
    /// Characterized class.
    pub class: WorkloadClass,
    /// Problem dimensionality (decision variables / search-space log2 / register).
    pub dimensionality: usize,
    /// Number of constraints.
    pub num_constraints: usize,
    /// Fraction of zero structure (0 = dense, 1 = fully sparse).
    pub sparsity: f64,
    /// Aggregate uncertainty in the problem data (0 = deterministic).
    pub uncertainty: f64,
    /// Required numerical precision in bits.
    pub precision_bits: u32,
    /// Optional execution deadline (ms).
    pub deadline_ms: Option<f64>,
    /// Estimated qubit requirement.
    pub n_qubits_estimate: usize,
}

/// Anything that can be characterized into [`WorkloadFeatures`].
pub trait Characterize {
    /// Extracts features.
    fn characterize(&self) -> WorkloadFeatures;
}

/// A generic described workload (used for synthetic experiments).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DescribedWorkload {
    /// Declared class.
    pub class: WorkloadClass,
    /// Dimensionality.
    pub dimensionality: usize,
    /// Constraints.
    pub num_constraints: usize,
    /// Sparsity.
    pub sparsity: f64,
    /// Uncertainty.
    pub uncertainty: f64,
    /// Precision bits.
    pub precision_bits: u32,
    /// Deadline.
    pub deadline_ms: Option<f64>,
    /// Qubit estimate.
    pub n_qubits_estimate: usize,
}

impl Characterize for DescribedWorkload {
    fn characterize(&self) -> WorkloadFeatures {
        // Minimum-size gate: a 1-qubit problem has no quantum benefit.
        let class = if self.n_qubits_estimate <= 1 {
            WorkloadClass::ClassicalRecommended
        } else {
            self.class
        };
        WorkloadFeatures {
            class,
            dimensionality: self.dimensionality,
            num_constraints: self.num_constraints,
            sparsity: self.sparsity,
            uncertainty: self.uncertainty,
            precision_bits: self.precision_bits,
            deadline_ms: self.deadline_ms,
            n_qubits_estimate: self.n_qubits_estimate,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trivial_workloads_are_classical() {
        let w = DescribedWorkload {
            class: WorkloadClass::UnstructuredSearch,
            dimensionality: 1,
            num_constraints: 0,
            sparsity: 0.0,
            uncertainty: 0.0,
            precision_bits: 53,
            deadline_ms: None,
            n_qubits_estimate: 1,
        };
        assert_eq!(w.characterize().class, WorkloadClass::ClassicalRecommended);
    }

    #[test]
    fn non_trivial_class_is_preserved() {
        let w = DescribedWorkload {
            class: WorkloadClass::GroundState,
            dimensionality: 8,
            num_constraints: 2,
            sparsity: 0.5,
            uncertainty: 0.1,
            precision_bits: 53,
            deadline_ms: Some(1000.0),
            n_qubits_estimate: 6,
        };
        assert_eq!(w.characterize().class, WorkloadClass::GroundState);
    }
}
