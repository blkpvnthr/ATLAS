//! M9.1 — Canonical machine-readable scientific claims registry.
//!
//! Each claim records its statement, assumptions, applicable context, the
//! **independent reference method**, acceptance criteria, known limitations,
//! uncertainty, reproduction instructions, and scientific maturity. Claims are
//! typed by kind (mathematical / numerical / performance / resource /
//! statistical / operational / hypothesis). Passing unit tests alone is **not**
//! sufficient evidence for every claim — the reference method and acceptance
//! criteria are explicit.

use serde::{Deserialize, Serialize};

/// The kind of scientific claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClaimKind {
    /// Mathematical correctness.
    Mathematical,
    /// Numerical correctness / parity.
    Numerical,
    /// Performance.
    Performance,
    /// Resource optimization quality.
    ResourceOptimization,
    /// Statistical.
    Statistical,
    /// Operational reliability.
    Operational,
    /// Research hypothesis (not an established result).
    Hypothesis,
}

/// Scientific maturity of a claim.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Maturity {
    /// Internally verified by ATLAS against an independent reference.
    InternallyVerified,
    /// Implemented but not independently verified.
    Scaffolded,
    /// A hypothesis / open question.
    Open,
    /// Blocked by a genuine limitation.
    Blocked,
}

/// A single scientific claim.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Claim {
    /// Stable identifier.
    pub id: String,
    /// The claim statement.
    pub statement: String,
    /// Kind.
    pub kind: ClaimKind,
    /// Mathematical assumptions.
    pub assumptions: Vec<String>,
    /// Applicable workload class / context.
    pub context: String,
    /// Independent reference method (distinct from the method under test).
    pub reference_method: String,
    /// Acceptance criteria.
    pub acceptance: String,
    /// Known limitations.
    pub limitations: Vec<String>,
    /// Quantitative uncertainty / tolerance.
    pub uncertainty: String,
    /// Reproduction instructions (command / test name).
    pub reproduce: String,
    /// Implementation version.
    pub version: String,
    /// Scientific maturity.
    pub maturity: Maturity,
}

/// The scientific claims registry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClaimsRegistry {
    /// All claims.
    pub claims: Vec<Claim>,
}

impl ClaimsRegistry {
    /// The standard registry of ATLAS's current scientific claims, each tied to
    /// a real independent reference and reproduction path.
    #[must_use]
    pub fn standard() -> Self {
        let v = env!("CARGO_PKG_VERSION");
        let c = |id: &str,
                 statement: &str,
                 kind: ClaimKind,
                 assumptions: &[&str],
                 context: &str,
                 reference: &str,
                 acceptance: &str,
                 limitations: &[&str],
                 uncertainty: &str,
                 reproduce: &str,
                 maturity: Maturity| Claim {
            id: id.into(),
            statement: statement.into(),
            kind,
            assumptions: assumptions.iter().map(|s| s.to_string()).collect(),
            context: context.into(),
            reference_method: reference.into(),
            acceptance: acceptance.into(),
            limitations: limitations.iter().map(|s| s.to_string()).collect(),
            uncertainty: uncertainty.into(),
            reproduce: reproduce.into(),
            version: v.into(),
            maturity,
        };
        Self {
            claims: vec![
                c("qubo-ising-equiv", "The QUBO↔Ising transform is energy-preserving for all assignments", ClaimKind::Mathematical,
                  &["binary variables", "s = 1-2x convention"], "optimization encoding",
                  "exhaustive enumeration of all 2^n assignments (independent of the transform code)",
                  "max |E_qubo - E_ising| < 1e-9 over all assignments; 400 random property cases",
                  &[], "< 1e-9 absolute", "cargo test -p atlas-opt", Maturity::InternallyVerified),
                c("qft-dft", "The QFT circuit implements the discrete Fourier transform", ClaimKind::Mathematical,
                  &["little-endian encoding"], "spectral transform",
                  "explicit DFT matrix constructed independently of the circuit", "max |U_qft - F| < 1e-9 for n=1..4",
                  &[], "< 1e-9", "cargo test -p atlas-algorithms qft", Maturity::InternallyVerified),
                c("qpe-eigenphase", "QPE recovers eigenphases of the model unitary", ClaimKind::Mathematical,
                  &["single-qubit phase unitary", "dyadic phase exactly representable"], "eigenphase estimation",
                  "analytically known eigenphases", "exact dyadic phase recovered with probability 1",
                  &["model unitary only; general controlled-U deferred"], "exact for dyadic; ≤1 LSB otherwise",
                  "cargo test -p atlas-algorithms qpe", Maturity::InternallyVerified),
                c("grover-analytic", "Grover amplifies marked states per sin²((2k+1)θ)", ClaimKind::Mathematical,
                  &["uniform start", "marked oracle"], "unstructured search",
                  "closed-form success probability + exhaustive search", "measured success = analytic within 1e-9",
                  &[], "< 1e-9", "cargo test -p atlas-algorithms grover", Maturity::InternallyVerified),
                c("vqe-ground", "VQE finds the ground-state energy of a Pauli Hamiltonian", ClaimKind::Numerical,
                  &["hardware-efficient ansatz", "tractable n"], "ground-state optimization",
                  "exact dense Hermitian diagonalization (Jacobi)", "|E_vqe - E_exact| < 1e-3 (TFIM err ~2e-13)",
                  &["heuristic; depth/restart dependent"], "problem-specific", "cargo test -p atlas-algorithms",
                  Maturity::InternallyVerified),
                c("paramshift-grad", "Parameter-shift gradients equal analytic/finite-difference gradients", ClaimKind::Numerical,
                  &["Pauli-generator rotations"], "differentiation",
                  "central finite differences + analytic single-gate derivative + PennyLane adjoint",
                  "max |Δ| < 1e-6 (PennyLane vs native ~2.5e-11)", &[], "< 1e-6",
                  "cargo test -p atlas-algorithms gradient", Maturity::InternallyVerified),
                c("xframework-fidelity", "Qiskit/Cirq/PennyLane reproduce the native statevector", ClaimKind::Numerical,
                  &["same canonical circuit", "endianness normalized"], "multi-framework execution",
                  "independent framework simulators (external implementations)",
                  "exact-backend fidelity 1.0 (dev ≤ 1e-9); qsim single-precision noted",
                  &["qsim is single precision (~1e-5)"], "≤ 1e-9 exact backends",
                  "ATLAS_BRIDGE_* cargo test -p atlas-interop --test bridge_live", Maturity::InternallyVerified),
                c("accel-parity", "The Rayon-parallel kernel is numerically identical to the scalar reference", ClaimKind::Numerical,
                  &["same op order within pairs"], "CPU acceleration",
                  "the preserved scalar Complex64 kernel", "max |Δ| < 1e-12 for n=1..8",
                  &[], "< 1e-12", "cargo test -p atlas-quantum accel", Maturity::InternallyVerified),
                c("density-channels", "Density-matrix Kraus channels match analytic channel actions", ClaimKind::Numerical,
                  &["single-qubit Kraus"], "noise modeling",
                  "analytic channel action + statevector (pure) + MC trajectory", "purity/population match analytic; MC within SE",
                  &["bounded n (4^n memory)"], "analytic exact; MC within SE", "cargo test -p atlas-sim density_matrix",
                  Maturity::InternallyVerified),
                c("complex32-contract", "Complex32 execution meets a defined precision contract or falls back to f64", ClaimKind::Numerical,
                  &["f32 arithmetic"], "GPU-precision readiness",
                  "the Complex64 CPU reference", "fidelity/prob-error measured vs f64; reject+fallback when unmet",
                  &["CPU f32 only; Metal GPU kernels SCAFFOLDED"], "contract-defined", "cargo test -p atlas-sim precision",
                  Maturity::InternallyVerified),
                c("resource-qubo", "QAOA recovers classical optima for allocation/placement/scheduling", ClaimKind::ResourceOptimization,
                  &["small instances", "integer data"], "resource optimization",
                  "exact DP / exhaustive enumeration", "QAOA recommendation equals classical optimum on tested instances",
                  &["small n; heuristic at scale"], "exact on tested instances", "cargo test -p atlas-resource quantum",
                  Maturity::InternallyVerified),
                c("zero-cost-policy", "No billable/physical/cloud/unregistered backend can execute", ClaimKind::Operational,
                  &["fail-closed policy"], "execution authorization",
                  "policy unit tests over the provider catalog + engine admission", "all such backends rejected; local-only authorized",
                  &[], "deterministic", "cargo test -p atlas-provider && cargo test -p atlas-meta", Maturity::InternallyVerified),
                c("adaptive-regret", "Adaptive selection achieves low regret vs hindsight-optimal", ClaimKind::Statistical,
                  &["backends differ in measured latency"], "meta-optimization",
                  "hindsight-optimal + fixed-backend baselines", "selection accuracy ≥ 0.5, mean regret < 3ms (synthetic executor)",
                  &["real native backends are latency-indistinguishable → regret at noise floor"], "reported with SE",
                  "cargo test -p atlas-meta", Maturity::InternallyVerified),
                c("metal-gpu", "Apple Metal GPU statevector acceleration", ClaimKind::Performance,
                  &["f32 precision contract"], "hardware acceleration",
                  "Complex64 CPU reference (pending)", "pending GPU kernel implementation + parity measurement",
                  &["GPU compute kernels not implemented (SCAFFOLDED)"], "not yet measured",
                  "n/a (unfinished)", Maturity::Scaffolded),
                c("mps-sim", "Matrix-product-state simulation with truncation", ClaimKind::Numerical,
                  &["bounded bond dimension"], "resource-aware representation",
                  "exact statevector (pending)", "pending complex-SVD-based MPS evolution",
                  &["needs validated complex SVD; nalgebra/faer evaluated"], "not yet measured",
                  "n/a (scaffolded)", Maturity::Scaffolded),
            ],
        }
    }

    /// Looks up a claim by id.
    #[must_use]
    pub fn get(&self, id: &str) -> Option<&Claim> {
        self.claims.iter().find(|c| c.id == id)
    }

    /// Count of claims at a given maturity.
    #[must_use]
    pub fn count(&self, maturity: Maturity) -> usize {
        self.claims
            .iter()
            .filter(|c| c.maturity == maturity)
            .count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_has_verified_and_scaffolded_claims() {
        let r = ClaimsRegistry::standard();
        assert!(r.count(Maturity::InternallyVerified) >= 10);
        assert!(
            r.count(Maturity::Scaffolded) >= 2,
            "Metal + MPS honestly scaffolded"
        );
        // Every claim has a non-empty independent reference method.
        assert!(r.claims.iter().all(|c| !c.reference_method.is_empty()));
    }

    #[test]
    fn scaffolded_claims_are_not_marked_verified() {
        let r = ClaimsRegistry::standard();
        assert_eq!(r.get("metal-gpu").unwrap().maturity, Maturity::Scaffolded);
        assert_eq!(r.get("mps-sim").unwrap().maturity, Maturity::Scaffolded);
    }

    #[test]
    fn registry_serializes() {
        let r = ClaimsRegistry::standard();
        let s = serde_json::to_string(&r).unwrap();
        let back: ClaimsRegistry = serde_json::from_str(&s).unwrap();
        assert_eq!(back.claims.len(), r.claims.len());
    }
}
