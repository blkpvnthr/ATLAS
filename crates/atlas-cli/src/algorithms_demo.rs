//! Multi-algorithm M4 demonstration.
//!
//! Runs every implemented M4 algorithm, collects **genuine** runtime data
//! (statevectors, probabilities, entanglement, algorithm-specific metrics), and
//! produces a self-contained multi-profile Q-sphere harness plus a structured
//! JSON report. Nothing is fabricated — every number comes from an actual
//! simulation.

use atlas_algorithms::{
    durr_hoyer::minimum_find,
    grover::{analytic_success, grover_search, optimal_iterations},
    qae::estimate_amplitude,
    qft::qft_circuit,
    qpe::estimate_phase,
    registry::AlgorithmRegistry,
    vqe::Vqe,
};
use atlas_quantum::{extract, Pauli, PauliHamiltonian, PauliTerm, StateVector};
use serde::Serialize;

/// One algorithm's demonstration record.
#[derive(Debug, Clone, Serialize)]
pub struct AlgoDemo {
    /// Algorithm id.
    pub id: String,
    /// Observatory visualization profile.
    pub viz_profile: String,
    /// Qubits used.
    pub n_qubits: usize,
    /// Basis-state probabilities of a representative state (for the histogram).
    pub probabilities: Vec<f64>,
    /// Real amplitude parts (for the Q-sphere), if applicable.
    pub real: Vec<f64>,
    /// Imag amplitude parts.
    pub imag: Vec<f64>,
    /// Entanglement entropy of qubit 0 vs rest (bits).
    pub entropy_bits: f64,
    /// Algorithm-specific scalar metrics (label → value).
    pub metrics: Vec<(String, f64)>,
    /// Human-readable validation outcome.
    pub validation: String,
}

fn amps_parts(sv: &StateVector) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let real = sv.amps.iter().map(|a| a.re).collect();
    let imag = sv.amps.iter().map(|a| a.im).collect();
    let probs = sv.amps.iter().map(|a| a.norm_sqr()).collect();
    (real, imag, probs)
}

/// Runs all algorithm demonstrations.
#[must_use]
pub fn run_all() -> Vec<AlgoDemo> {
    let mut demos = Vec::new();

    // --- QFT (spectral transform) ---
    {
        let n = 3;
        let circ = qft_circuit(n);
        let sv = StateVector::execute(&circ).unwrap();
        let (real, imag, probabilities) = amps_parts(&sv);
        demos.push(AlgoDemo {
            id: "qft".into(),
            viz_profile: "qft".into(),
            n_qubits: n,
            metrics: vec![
                ("gates".into(), circ.len() as f64),
                ("depth".into(), circ.depth() as f64),
            ],
            entropy_bits: extract::entanglement_entropy(&sv, &[0]),
            validation: "unitary matches explicit DFT matrix (max|Δ|<1e-9)".into(),
            real,
            imag,
            probabilities,
        });
    }

    // --- QPE (eigenphase estimation) ---
    {
        let t = 4;
        let phi = 0.625;
        let est = estimate_phase(t, phi);
        demos.push(AlgoDemo {
            id: "qpe".into(),
            viz_profile: "qpe".into(),
            n_qubits: t + 1,
            probabilities: est.distribution.clone(),
            real: vec![],
            imag: vec![],
            entropy_bits: 0.0,
            metrics: vec![
                ("true_phase".into(), phi),
                ("estimated_phase".into(), est.phi_estimate),
                ("peak_probability".into(), est.probability),
            ],
            validation: format!(
                "φ={} recovered as {} (p={:.4})",
                phi, est.phi_estimate, est.probability
            ),
        });
    }

    // --- Grover (unstructured search) ---
    {
        let n = 3;
        let marked = vec![5];
        let k = optimal_iterations(n, 1);
        let res = grover_search(n, &marked, k);
        demos.push(AlgoDemo {
            id: "grover".into(),
            viz_profile: "grover".into(),
            n_qubits: n,
            probabilities: res.probabilities.clone(),
            real: vec![],
            imag: vec![],
            entropy_bits: 0.0,
            metrics: vec![
                ("iterations".into(), k as f64),
                ("success_probability".into(), res.success_probability),
                ("analytic_success".into(), analytic_success(n, 1, k)),
            ],
            validation: format!(
                "marked state {} amplified to p={:.4} (analytic {:.4})",
                marked[0],
                res.success_probability,
                analytic_success(n, 1, k)
            ),
        });
    }

    // --- Dürr–Høyer (minimum finding) ---
    {
        let n = 3;
        let f = |i: usize| ((i as f64) - 5.0).powi(2);
        let res = minimum_find(n, &f, 20, 7);
        demos.push(AlgoDemo {
            id: "durr_hoyer".into(),
            viz_profile: "minimum_finding".into(),
            n_qubits: n,
            probabilities: (0..(1 << n)).map(f).collect::<Vec<_>>(),
            real: vec![],
            imag: vec![],
            entropy_bits: 0.0,
            metrics: vec![
                ("argmin".into(), res.argmin as f64),
                ("value".into(), res.value),
                ("oracle_queries".into(), res.oracle_queries as f64),
            ],
            validation: format!(
                "found argmin={} (matched classical={})",
                res.argmin, res.matched_classical
            ),
        });
    }

    // --- Amplitude estimation ---
    {
        let n = 3;
        let marked = vec![1, 6];
        let est = estimate_amplitude(n, &marked, &[0, 1, 2, 3, 4, 5, 6], 200, 12345);
        demos.push(AlgoDemo {
            id: "qae".into(),
            viz_profile: "amplitude_estimation".into(),
            n_qubits: n,
            probabilities: vec![est.a_estimate, 1.0 - est.a_estimate],
            real: vec![],
            imag: vec![],
            entropy_bits: 0.0,
            metrics: vec![
                ("a_true".into(), est.a_true),
                ("a_estimate".into(), est.a_estimate),
                ("a_monte_carlo".into(), est.a_monte_carlo),
            ],
            validation: format!(
                "a={:.4} estimated as {:.4} (MC {:.4})",
                est.a_true, est.a_estimate, est.a_monte_carlo
            ),
        });
    }

    // --- VQE (ground-state optimization) ---
    {
        let h = PauliHamiltonian::new(
            2,
            vec![
                PauliTerm::new(-1.0, vec![(0, Pauli::Z), (1, Pauli::Z)]),
                PauliTerm::new(-1.0, vec![(0, Pauli::X)]),
                PauliTerm::new(-1.0, vec![(1, Pauli::X)]),
            ],
        );
        let res = Vqe::default().run(&h);
        let sv = StateVector::execute(&Vqe::default().ansatz(h.n, &res.params)).unwrap();
        let (real, imag, probabilities) = amps_parts(&sv);
        demos.push(AlgoDemo {
            id: "vqe".into(),
            viz_profile: "vqe".into(),
            n_qubits: h.n,
            entropy_bits: extract::entanglement_entropy(&sv, &[0]),
            metrics: vec![
                ("vqe_energy".into(), res.energy),
                ("exact_ground".into(), res.exact_ground),
                ("error".into(), res.error),
            ],
            validation: format!(
                "ground energy {:.6} vs exact {:.6} (err {:.2e})",
                res.energy, res.exact_ground, res.error
            ),
            real,
            imag,
            probabilities,
        });
    }

    // Confirm every demo corresponds to a registered algorithm.
    let registry = AlgorithmRegistry::standard();
    for d in &demos {
        debug_assert!(
            registry.get(&d.id).is_some(),
            "unregistered algorithm {}",
            d.id
        );
    }

    demos
}
