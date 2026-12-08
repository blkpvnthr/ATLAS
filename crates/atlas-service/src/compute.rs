//! §6 synchronous compute endpoints: quantum fidelity kernel + generic
//! variational circuit optimization. These expose existing `atlas-algorithms`
//! capabilities through the service with independent reference comparisons; they
//! are bounded (small inputs) and $0.00. No financial semantics.

use serde_json::{json, Value};

use atlas_algorithms::qkernel::{
    kernel_matrix, linear_kernel, quantum_kernel, rbf_kernel, validate_psd_symmetric,
};
use atlas_algorithms::vqe::Vqe;
use atlas_quantum::pauli::{Pauli, PauliHamiltonian, PauliTerm};

use crate::model::ApiError;

/// Computes the fidelity quantum kernel over `data`, alongside classical linear
/// and RBF kernels on the identical data, with a PSD + symmetry check.
pub fn quantum_kernel_compute(data: &[Vec<f64>], reps: usize) -> Result<Value, ApiError> {
    let m = data.len();
    if m == 0 || m > 32 {
        return Err(ApiError::new(
            "invalid_kernel",
            "data must have 1..=32 points",
        ));
    }
    if data.iter().any(|p| p.is_empty() || p.len() > 8) {
        return Err(ApiError::new(
            "invalid_kernel",
            "each point dim must be 1..=8",
        ));
    }
    let reps = reps.clamp(1, 3);
    let qk = kernel_matrix(data, |x, y| quantum_kernel(x, y, reps));
    let lin = kernel_matrix(data, linear_kernel);
    let rbf = kernel_matrix(data, |x, y| rbf_kernel(x, y, 1.0));
    let (symmetric, psd, min_eig) = validate_psd_symmetric(&qk, m, 1e-9);
    Ok(json!({
        "m": m,
        "reps": reps,
        "quantum_kernel": qk,      // row-major m*m
        "linear_kernel": lin,
        "rbf_kernel": rbf,
        "symmetric": symmetric,
        "psd": psd,
        "min_eigenvalue": min_eig,
        "reference": "classical linear + RBF kernels on identical data",
        "cost_usd": 0.0,
        "note": "fidelity quantum kernel (sim-only); PSD + symmetry validated. No predictive-advantage claim.",
    }))
}

fn parse_pauli(s: &str) -> Pauli {
    match s {
        "X" | "x" => Pauli::X,
        "Y" | "y" => Pauli::Y,
        "Z" | "z" => Pauli::Z,
        _ => Pauli::I,
    }
}

/// Generic variational circuit optimization over a caller-declared Pauli
/// Hamiltonian; minimizes ⟨H⟩ via the hardware-efficient VQE ansatz and compares
/// against the exact ground energy (independent dense-diagonalization reference).
pub fn variational_compute(
    n: usize,
    terms: &Value,
    layers: usize,
    max_iters: usize,
) -> Result<Value, ApiError> {
    if n == 0 || n > 8 {
        return Err(ApiError::new("invalid_variational", "n must be 1..=8"));
    }
    let arr = terms
        .as_array()
        .ok_or_else(|| ApiError::new("invalid_variational", "terms must be an array"))?;
    if arr.is_empty() || arr.len() > 64 {
        return Err(ApiError::new(
            "invalid_variational",
            "1..=64 Hamiltonian terms",
        ));
    }
    let mut pterms = Vec::new();
    for t in arr {
        let coeff = t.get("coeff").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let ops_json = t
            .get("ops")
            .and_then(|v| v.as_array())
            .ok_or_else(|| ApiError::new("invalid_variational", "term.ops must be an array"))?;
        let mut ops = Vec::new();
        for op in ops_json {
            let pair = op
                .as_array()
                .ok_or_else(|| ApiError::new("invalid_variational", "op must be [qubit, pauli]"))?;
            let q = pair.first().and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            let p = pair.get(1).and_then(|v| v.as_str()).unwrap_or("I");
            if q >= n {
                return Err(ApiError::new(
                    "invalid_variational",
                    "op qubit out of range",
                ));
            }
            ops.push((q, parse_pauli(p)));
        }
        pterms.push(PauliTerm::new(coeff, ops));
    }
    let h = PauliHamiltonian::new(n, pterms);

    let vqe = Vqe {
        layers: layers.clamp(1, 3),
        max_iters: max_iters.clamp(50, 1500),
        restarts: 4,
    };
    let res = vqe.run(&h);
    Ok(json!({
        "n": n,
        "energy": res.energy,
        "exact_ground": res.exact_ground,
        "error": res.error,
        "params": res.params,
        "convergence": res.convergence,
        "verdict": if res.error < 1e-3 { "Verified" } else { "Inconclusive" },
        "evaluator": "atlas_local_harness",
        "reference": "exact dense diagonalization (ground energy)",
        "cost_usd": 0.0,
        "note": "generic variational optimization (sim-only); not a predictive model.",
    }))
}
