//! Capability discovery (M10 §5/§9/§15): algorithms, backends, hardware,
//! representations, scientific claims, health, version. Everything is read
//! straight from the existing engine registries — nothing is fabricated.

use serde_json::{json, Value};

use atlas_algorithms::registry::AlgorithmRegistry;
use atlas_provider::{authorized_providers, standard_catalog, CostPolicy};
use atlas_verify::claims::ClaimsRegistry;
use atlas_verify::verification::StrixAssessment;

/// Engine version + build identity.
#[must_use]
pub fn version() -> Value {
    json!({
        "engine": "ATLAS",
        "version": env!("CARGO_PKG_VERSION"),
        "contract": crate::model::SCHEMA_VERSION,
        "optimize_contract": atlas_optimize::CONTRACT_VERSION,
        "rust_native": true,
    })
}

/// Liveness/health with a zero-cost attestation.
#[must_use]
pub fn health() -> Value {
    json!({
        "status": "ok",
        "external_cost_budget_usd": 0.0,
        "zero_cost_policy": "fail_closed",
    })
}

/// The algorithm registry (M4 families + metadata + viz profiles).
#[must_use]
pub fn algorithms() -> Value {
    serde_json::to_value(AlgorithmRegistry::standard()).unwrap_or(Value::Null)
}

/// Backend discovery: the provider catalog + the backends the zero-cost policy
/// actually authorizes (local simulators only).
#[must_use]
pub fn backends() -> Value {
    let catalog = standard_catalog();
    let policy = CostPolicy::default();
    let authorized = authorized_providers(&catalog, &policy);
    json!({
        "catalog": catalog,
        "authorized": authorized,
        "native_always_available": "rust.statevector",
        "policy": {
            "max_budget_usd": 0.0,
            "fail_closed": true,
            "billable_disabled": true,
            "physical_disabled": true,
        }
    })
}

/// Hardware capability discovery (CPU/SIMD/Metal) — probed, never inferred.
#[must_use]
pub fn hardware() -> Value {
    let reps = vec![
        "exact_statevector".to_string(),
        "complex32".to_string(),
        "metal_gpu".to_string(),
        "density_matrix".to_string(),
        "matrix_product_state".to_string(),
    ];
    let profile = atlas_sim::detect_hardware(reps);
    let device = if let atlas_sim::hw::Capability::Detected(name) = &profile.metal {
        Some(name.clone())
    } else {
        None
    };
    let metal = atlas_sim::precision::MetalStatus::current(device);
    json!({
        "profile": profile,
        "metal": metal,
        "note": "Metal device discovery is distinct from operational GPU acceleration; both are reported explicitly.",
    })
}

/// Simulation-representation discovery with operational maturity.
#[must_use]
pub fn representations() -> Value {
    json!([
        {"id":"exact_statevector","precision":"complex64","maturity":"operational","note":"double-precision reference"},
        {"id":"complex32","precision":"complex32","maturity":"operational","note":"single precision, accuracy-gated vs f64 with explicit fallback"},
        {"id":"metal_gpu","precision":"complex32","maturity":if cfg!(target_os="macos") {"operational"} else {"unavailable_on_platform"},"note":"Apple Metal GPU statevector (macOS only), validated vs f64 CPU within f32 tolerance"},
        {"id":"density_matrix","precision":"complex64","maturity":"operational","note":"mixed states + Kraus channels"},
        {"id":"matrix_product_state","precision":"complex64","maturity":"operational","note":"bounded bond dimension; tracks discarded weight; validated vs exact statevector"},
    ])
}

/// The scientific claims registry + STRIX status (internal vs independent).
#[must_use]
pub fn claims() -> Value {
    json!({
        "claims": ClaimsRegistry::standard(),
        "strix": StrixAssessment::current(),
        "note": "Local ATLAS verification is explicitly NOT independent STRIX verification.",
    })
}

/// The generalized optimization workload kinds this engine accepts.
#[must_use]
pub fn optimization_capabilities() -> Value {
    json!({
        "contract": atlas_optimize::CONTRACT_VERSION,
        "kinds": [
            "feature_selection","temporal_window","latent_representation","clustering",
            "hyperparameter","kernel","variational_predictive","expert_weight",
            "multi_objective","constrained_allocation","resource_optimization","algorithm_selection"
        ],
        "objectives": ["feature_selection","qubo","expert_weight","registered","continuous","multi_objective"],
        "algorithms": ["exact","greedy","simulated_annealing","qaoa","qaoa_gradient","nelder_mead_multistart","exact_pareto_enumeration"],
        "compute_endpoints": ["/compute/kernel (quantum fidelity kernel vs linear/RBF)","/compute/variational (VQE vs exact ground energy)"],
        "data_access": "none — caller supplies coefficients/fingerprints; ATLAS never reads raw datasets",
    })
}
