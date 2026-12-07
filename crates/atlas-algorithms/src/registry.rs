//! Canonical quantum algorithm registry and autonomous selection (M4 §3, §6).
//!
//! The registry describes algorithm families with rich metadata so the runtime
//! can reason about *fundamentally different* algorithms — not assume every
//! workload is a QUBO or a variational problem. Selection is deterministic and
//! auditable, and explicitly refuses to fabricate quantum applicability for
//! workloads better served classically.

use serde::{Deserialize, Serialize};

/// Broad algorithm families ATLAS distinguishes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlgorithmFamily {
    /// QUBO/Ising combinatorial optimization (QAOA).
    CombinatorialOptimization,
    /// Unstructured search (Grover).
    UnstructuredSearch,
    /// Minimum finding over an oracle function (Dürr–Høyer).
    MinimumFinding,
    /// Amplitude / probability estimation (QAE).
    ProbabilityEstimation,
    /// Spectral transform (QFT).
    SpectralTransform,
    /// Eigenphase estimation (QPE).
    EigenphaseEstimation,
    /// Hamiltonian ground-state optimization (VQE).
    GroundStateOptimization,
}

/// Explicit maturity classification (mirrors the ledger).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Maturity {
    /// Implemented and validated by automated tests/numerical checks.
    Verified,
    /// Implemented and demonstrated end-to-end at runtime.
    Operational,
    /// Implemented but not yet validated.
    Scaffolded,
    /// Intentionally out of scope.
    Deferred,
    /// Blocked by a genuine platform/hardware limitation.
    Blocked,
}

/// Differentiation support of an algorithm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Differentiability {
    /// Not variational / no gradients.
    None,
    /// Variational with parameter-shift gradients.
    ParameterShift,
}

/// A rich descriptor of one algorithm.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AlgorithmDescriptor {
    /// Stable identity (e.g. `"qaoa"`).
    pub id: String,
    /// Semantic version.
    pub version: String,
    /// Family.
    pub family: AlgorithmFamily,
    /// Mathematical problem kinds it accepts.
    pub problem_compat: Vec<String>,
    /// Required input representation.
    pub input_repr: String,
    /// Quantum-state encoding used.
    pub encoding: String,
    /// Observables measured.
    pub observables: String,
    /// Differentiation support.
    pub differentiability: Differentiability,
    /// Backend ids it can execute on.
    pub backend_compat: Vec<String>,
    /// Qubit-count resource hint `f(problem_size)`.
    pub resource_hint: String,
    /// Computational-complexity assumption.
    pub complexity: String,
    /// Measurement requirement.
    pub measurement: String,
    /// Solution reconstruction method.
    pub reconstruction: String,
    /// Scientific validation strategy.
    pub validation: String,
    /// Visualization profile id for the Observatory.
    pub viz_profile: String,
    /// Maturity.
    pub maturity: Maturity,
    /// One-line description.
    pub description: String,
}

/// The algorithm registry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlgorithmRegistry {
    /// All descriptors.
    pub entries: Vec<AlgorithmDescriptor>,
}

impl AlgorithmRegistry {
    /// The standard registry of all implemented M4 algorithms.
    #[must_use]
    pub fn standard() -> Self {
        let all_backends = || {
            vec![
                "rust.statevector".to_string(),
                "qiskit.aer".to_string(),
                "cirq.simulator".to_string(),
                "cirq.qsim".to_string(),
                "pennylane.default_qubit".to_string(),
                "pennylane.lightning_qubit".to_string(),
            ]
        };
        let d = |id: &str,
                 family: AlgorithmFamily,
                 problem: &[&str],
                 input: &str,
                 encoding: &str,
                 obs: &str,
                 diff: Differentiability,
                 backends: Vec<String>,
                 res: &str,
                 cx: &str,
                 meas: &str,
                 recon: &str,
                 val: &str,
                 viz: &str,
                 mat: Maturity,
                 desc: &str| AlgorithmDescriptor {
            id: id.into(),
            version: "1.0.0".into(),
            family,
            problem_compat: problem.iter().map(|s| s.to_string()).collect(),
            input_repr: input.into(),
            encoding: encoding.into(),
            observables: obs.into(),
            differentiability: diff,
            backend_compat: backends,
            resource_hint: res.into(),
            complexity: cx.into(),
            measurement: meas.into(),
            reconstruction: recon.into(),
            validation: val.into(),
            viz_profile: viz.into(),
            maturity: mat,
            description: desc.into(),
        };

        Self {
            entries: vec![
                d(
                    "qaoa",
                    AlgorithmFamily::CombinatorialOptimization,
                    &["qubo", "ising"],
                    "OptimizationProblem / Ising",
                    "computational basis",
                    "diagonal Ising Hamiltonian",
                    Differentiability::ParameterShift,
                    all_backends(),
                    "n = problem vars + slack",
                    "heuristic; depth-p ansatz",
                    "basis sampling",
                    "argmax / top-k feasible projection",
                    "vs exact ground state + classical solver",
                    "qaoa",
                    Maturity::Verified,
                    "Quantum Approximate Optimization Algorithm",
                ),
                d(
                    "grover",
                    AlgorithmFamily::UnstructuredSearch,
                    &["marked_set", "oracle"],
                    "marked basis states / oracle predicate",
                    "uniform superposition",
                    "marked-state projector",
                    Differentiability::None,
                    vec!["rust.statevector".into()],
                    "n = log2(search space)",
                    "O(sqrt(N/M)) queries",
                    "basis sampling",
                    "argmax marked state",
                    "vs analytic sin²((2k+1)θ) + exhaustive search",
                    "grover",
                    Maturity::Verified,
                    "Grover search / amplitude amplification (gate circuit for n≤3)",
                ),
                d(
                    "qft",
                    AlgorithmFamily::SpectralTransform,
                    &["amplitude_vector"],
                    "statevector",
                    "computational basis",
                    "transformed amplitudes",
                    Differentiability::None,
                    all_backends(),
                    "n = register width",
                    "O(n²) gates",
                    "state tomography / amplitudes",
                    "inverse-transform / direct readout",
                    "vs explicit DFT matrix",
                    "qft",
                    Maturity::Verified,
                    "Quantum Fourier Transform and inverse",
                ),
                d(
                    "qpe",
                    AlgorithmFamily::EigenphaseEstimation,
                    &["unitary", "eigenstate"],
                    "controlled unitary + eigenstate",
                    "phase register + eigenstate",
                    "phase-register distribution",
                    Differentiability::None,
                    all_backends(),
                    "n = t (precision) + target",
                    "O(t²) + controlled-U^(2^k)",
                    "phase-register measurement",
                    "argmax m → φ=m/2^t",
                    "vs analytically known eigenphases",
                    "qpe",
                    Maturity::Verified,
                    "Quantum Phase Estimation",
                ),
                d(
                    "durr_hoyer",
                    AlgorithmFamily::MinimumFinding,
                    &["oracle_function"],
                    "f: index → value",
                    "uniform superposition",
                    "threshold-marked projector",
                    Differentiability::None,
                    vec!["rust.statevector".into()],
                    "n = log2(domain)",
                    "O(sqrt(N)) expected queries",
                    "basis sampling (seeded)",
                    "incumbent index",
                    "vs classical minimum",
                    "minimum_finding",
                    Maturity::Verified,
                    "Dürr–Høyer quantum minimum finding",
                ),
                d(
                    "qae",
                    AlgorithmFamily::ProbabilityEstimation,
                    &["preparation", "good_set"],
                    "state preparation + good subspace",
                    "uniform superposition",
                    "good-subspace indicator",
                    Differentiability::None,
                    vec!["rust.statevector".into()],
                    "n = preparation width",
                    "amplified estimation of a=M/N",
                    "sampled (seeded) per Grover power",
                    "MLE over θ → a=sin²θ",
                    "vs known amplitude + classical Monte Carlo",
                    "amplitude_estimation",
                    Maturity::Verified,
                    "Maximum-likelihood amplitude estimation",
                ),
                d(
                    "vqe",
                    AlgorithmFamily::GroundStateOptimization,
                    &["pauli_hamiltonian"],
                    "PauliHamiltonian",
                    "hardware-efficient ansatz",
                    "general Pauli Hamiltonian",
                    Differentiability::ParameterShift,
                    all_backends(),
                    "n = Hamiltonian qubits",
                    "variational; layered ansatz",
                    "expectation (Pauli)",
                    "ground-state energy + parameters",
                    "vs exact dense diagonalization",
                    "vqe",
                    Maturity::Verified,
                    "Variational Quantum Eigensolver",
                ),
            ],
        }
    }

    /// Looks up a descriptor by id.
    #[must_use]
    pub fn get(&self, id: &str) -> Option<&AlgorithmDescriptor> {
        self.entries.iter().find(|e| e.id == id)
    }

    /// All descriptors in a family.
    #[must_use]
    pub fn by_family(&self, family: AlgorithmFamily) -> Vec<&AlgorithmDescriptor> {
        self.entries.iter().filter(|e| e.family == family).collect()
    }
}

/// Characterization of an incoming workload.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkloadClass {
    /// Combinatorial optimization (QUBO/Ising).
    CombinatorialOptimization,
    /// Unstructured search.
    UnstructuredSearch,
    /// Minimum finding over an oracle.
    MinimumFinding,
    /// Probability/amplitude estimation.
    ProbabilityEstimation,
    /// Spectral transformation.
    SpectralTransform,
    /// Eigenphase estimation.
    EigenphaseEstimation,
    /// Hamiltonian ground state.
    GroundState,
    /// Better served by classical computation (no genuine quantum applicability).
    ClassicalRecommended,
}

/// A workload profile driving algorithm selection.
#[derive(Debug, Clone, Copy)]
pub struct WorkloadProfile {
    /// The characterized class.
    pub class: WorkloadClass,
    /// Problem size in qubits.
    pub n_qubits: usize,
}

/// A selection decision with an auditable rationale.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AlgorithmSelection {
    /// Chosen algorithm id (None if classical is recommended).
    pub algorithm: Option<String>,
    /// Rationale for selection or rejection.
    pub rationale: String,
}

/// Maps a workload class to the family that serves it.
fn family_for(class: WorkloadClass) -> Option<AlgorithmFamily> {
    Some(match class {
        WorkloadClass::CombinatorialOptimization => AlgorithmFamily::CombinatorialOptimization,
        WorkloadClass::UnstructuredSearch => AlgorithmFamily::UnstructuredSearch,
        WorkloadClass::MinimumFinding => AlgorithmFamily::MinimumFinding,
        WorkloadClass::ProbabilityEstimation => AlgorithmFamily::ProbabilityEstimation,
        WorkloadClass::SpectralTransform => AlgorithmFamily::SpectralTransform,
        WorkloadClass::EigenphaseEstimation => AlgorithmFamily::EigenphaseEstimation,
        WorkloadClass::GroundState => AlgorithmFamily::GroundStateOptimization,
        WorkloadClass::ClassicalRecommended => return None,
    })
}

/// Deterministically selects an algorithm for a workload profile.
///
/// Returns a selection whose `algorithm` is `None` when the workload is better
/// served classically (ATLAS does not fabricate quantum applicability), or when
/// the problem is trivially small.
#[must_use]
pub fn select_algorithm(
    registry: &AlgorithmRegistry,
    profile: &WorkloadProfile,
) -> AlgorithmSelection {
    let Some(family) = family_for(profile.class) else {
        return AlgorithmSelection {
            algorithm: None,
            rationale:
                "workload characterized as classically-preferable; no quantum algorithm selected"
                    .into(),
        };
    };
    if profile.n_qubits == 0 {
        return AlgorithmSelection {
            algorithm: None,
            rationale: "trivial (0-qubit) workload; classical computation selected".into(),
        };
    }
    match registry.by_family(family).first() {
        Some(desc) => AlgorithmSelection {
            algorithm: Some(desc.id.clone()),
            rationale: format!(
                "selected '{}' (family={:?}, maturity={:?}) for {:?} workload at n_qubits={}",
                desc.id, desc.family, desc.maturity, profile.class, profile.n_qubits
            ),
        },
        None => AlgorithmSelection {
            algorithm: None,
            rationale: format!("no algorithm registered for family {family:?}"),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_contains_all_families() {
        let r = AlgorithmRegistry::standard();
        for fam in [
            AlgorithmFamily::CombinatorialOptimization,
            AlgorithmFamily::UnstructuredSearch,
            AlgorithmFamily::MinimumFinding,
            AlgorithmFamily::ProbabilityEstimation,
            AlgorithmFamily::SpectralTransform,
            AlgorithmFamily::EigenphaseEstimation,
            AlgorithmFamily::GroundStateOptimization,
        ] {
            assert!(!r.by_family(fam).is_empty(), "missing family {fam:?}");
        }
        assert_eq!(r.entries.len(), 7);
    }

    #[test]
    fn selection_routes_by_class() {
        let r = AlgorithmRegistry::standard();
        let cases = [
            (WorkloadClass::CombinatorialOptimization, "qaoa"),
            (WorkloadClass::UnstructuredSearch, "grover"),
            (WorkloadClass::MinimumFinding, "durr_hoyer"),
            (WorkloadClass::ProbabilityEstimation, "qae"),
            (WorkloadClass::SpectralTransform, "qft"),
            (WorkloadClass::EigenphaseEstimation, "qpe"),
            (WorkloadClass::GroundState, "vqe"),
        ];
        for (class, expect) in cases {
            let sel = select_algorithm(&r, &WorkloadProfile { class, n_qubits: 4 });
            assert_eq!(sel.algorithm.as_deref(), Some(expect), "{}", sel.rationale);
        }
    }

    #[test]
    fn classical_workloads_are_not_forced_onto_quantum() {
        let r = AlgorithmRegistry::standard();
        let sel = select_algorithm(
            &r,
            &WorkloadProfile {
                class: WorkloadClass::ClassicalRecommended,
                n_qubits: 4,
            },
        );
        assert!(sel.algorithm.is_none(), "{}", sel.rationale);
    }

    #[test]
    fn registry_serializes() {
        let r = AlgorithmRegistry::standard();
        let s = serde_json::to_string(&r).unwrap();
        let back: AlgorithmRegistry = serde_json::from_str(&s).unwrap();
        assert_eq!(back.entries.len(), 7);
    }
}
