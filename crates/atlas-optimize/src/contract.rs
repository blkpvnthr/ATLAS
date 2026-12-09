//! Versioned, transport-independent optimization contract (Phase A §4–§6).
//!
//! These types are the single canonical contract consumed by BOTH the HTTP
//! service (`atlas-service`) and any local-IPC C-Engine connector. They are
//! **domain-independent**: ATLAS receives already-computed coefficients /
//! declared objectives and returns a solution + evidence. ATLAS never accesses
//! raw datasets or evaluation data — the caller (e.g. C-Engine) supplies
//! train-only coefficients and fingerprints.
//!
//! Objectives are either **declarative** ([`Objective`] variants) or reference a
//! **server-registered handler** by id. Arbitrary client code execution is never
//! permitted.

use serde::{Deserialize, Serialize};

/// Contract schema version.
pub const CONTRACT_VERSION: &str = "atlas.optimize.v1";

/// The family of optimization workload (§4). Domain-independent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OptimizationKind {
    /// Select a subset of features (combinatorial).
    FeatureSelection,
    /// Optimize an observation window / sampling / lookback / horizon.
    TemporalWindow,
    /// Optimize a latent representation (dims, clustering).
    LatentRepresentation,
    /// Clustering parameters.
    Clustering,
    /// Model hyperparameters.
    Hyperparameter,
    /// Kernel parameters.
    Kernel,
    /// Variational predictive model parameters.
    VariationalPredictive,
    /// Mixture-of-experts weight vector (simplex-constrained).
    ExpertWeight,
    /// Multiple competing objectives.
    MultiObjective,
    /// Constrained resource allocation.
    ConstrainedAllocation,
    /// Computational resource optimization.
    ResourceOptimization,
    /// Algorithm-selection experimentation.
    AlgorithmSelection,
}

/// Objective sense.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObjectiveSense {
    /// Lower is better.
    Minimize,
    /// Higher is better.
    Maximize,
}

/// An at-most-`limit` constraint over a group of variable indices.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupConstraint {
    /// Variable indices in the group.
    pub members: Vec<usize>,
    /// Maximum number that may be selected.
    pub limit: usize,
}

/// Declarative feature-selection objective. All coefficients are supplied by
/// the caller (computed from *authorized training observations only*).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeatureSelectionSpec {
    /// Per-feature predictive relevance (higher = more useful). Length = n.
    pub relevance: Vec<f64>,
    /// Symmetric pairwise redundancy penalties `redundancy[i][j]` (n×n).
    #[serde(default)]
    pub redundancy: Vec<Vec<f64>>,
    /// Per-feature computational cost penalty (length n, optional).
    #[serde(default)]
    pub cost: Vec<f64>,
    /// Weight on the redundancy penalty.
    #[serde(default)]
    pub lambda_redundancy: f64,
    /// Weight on the cost penalty.
    #[serde(default)]
    pub lambda_cost: f64,
    /// Target cardinality (number of features). None = unconstrained count.
    #[serde(default)]
    pub cardinality: Option<usize>,
    /// Penalty weight enforcing the cardinality target.
    #[serde(default)]
    pub lambda_cardinality: f64,
    /// Features that must be selected.
    #[serde(default)]
    pub mandatory: Vec<usize>,
    /// Features that must not be selected.
    #[serde(default)]
    pub excluded: Vec<usize>,
    /// At-most-limit group constraints.
    #[serde(default)]
    pub groups: Vec<GroupConstraint>,
}

/// Expert-weight (mixture-of-experts) objective: minimize
/// `wᵀ Σ w − μᵀ w` on the probability simplex (w ≥ 0, Σw = 1), with optional
/// per-expert bounds. `covariance` captures correlated errors; `mean_skill`
/// rewards predictive calibration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpertWeightSpec {
    /// Per-expert skill/calibration score (reward). Length = m.
    pub mean_skill: Vec<f64>,
    /// Symmetric m×m error-covariance (penalize correlated error).
    pub covariance: Vec<Vec<f64>>,
    /// Risk-aversion weight on the covariance term.
    #[serde(default = "one")]
    pub lambda_risk: f64,
    /// Optional per-expert upper bound (default 1.0 each).
    #[serde(default)]
    pub max_weight: Option<f64>,
}

fn one() -> f64 {
    1.0
}

/// A declarative or registered objective.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Objective {
    /// Feature-selection objective.
    FeatureSelection(FeatureSelectionSpec),
    /// Direct QUBO: `sense`(`Σ linear_i x_i + Σ quadratic_(i,j) x_i x_j`).
    Qubo {
        /// Linear coefficients (length n).
        linear: Vec<f64>,
        /// Quadratic coefficients as `(i, j, value)` with `i < j`.
        quadratic: Vec<(usize, usize, f64)>,
        /// Sense.
        sense: ObjectiveSense,
    },
    /// Expert-weight simplex objective.
    ExpertWeight(ExpertWeightSpec),
    /// A server-registered synthetic benchmark (positive control with a known
    /// reference optimum). `handler` ∈ {`sphere`, `max_cut_ring`}.
    Registered {
        /// Registered handler id.
        handler: String,
        /// Handler parameters.
        #[serde(default)]
        params: serde_json::Value,
    },
    /// General continuous optimization (§6).
    Continuous {
        /// The declarative continuous form.
        spec: crate::continuous::ContinuousForm,
    },
    /// Constrained multi-objective optimization (§6).
    MultiObjective {
        /// The multi-objective problem.
        spec: crate::multi_objective::MultiObjectiveSpec,
    },
}

/// Resource / policy budgets (§5).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Budgets {
    /// Max wall-clock runtime (ms). 0 = unbounded.
    #[serde(default)]
    pub runtime_ms: u64,
    /// Max memory (bytes). 0 = unbounded.
    #[serde(default)]
    pub memory_bytes: u64,
    /// Max external spend (USD). MUST be 0.0 (zero-cost policy).
    #[serde(default)]
    pub external_spend_usd: f64,
}

impl Default for Budgets {
    fn default() -> Self {
        Self {
            runtime_ms: 0,
            memory_bytes: 0,
            external_spend_usd: 0.0,
        }
    }
}

/// A versioned optimization request (§5).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimizationRequest {
    /// Contract version (must be [`CONTRACT_VERSION`]).
    #[serde(default = "contract_version")]
    pub contract: String,
    /// Workload family.
    pub workload: OptimizationKind,
    /// Optional experiment identity (e.g. `E56`).
    #[serde(default)]
    pub experiment_id: Option<String>,
    /// The objective.
    pub objective: Objective,
    /// Permitted algorithms (empty = ATLAS chooses). Ids: `exact`, `greedy`,
    /// `simulated_annealing`, `qaoa`.
    #[serde(default)]
    pub permitted_algorithms: Vec<String>,
    /// Input artifact fingerprint (caller-provided; opaque to ATLAS).
    #[serde(default)]
    pub input_fingerprint: Option<String>,
    /// Dataset fingerprint (caller-provided; opaque to ATLAS — never raw data).
    #[serde(default)]
    pub dataset_fingerprint: Option<String>,
    /// Opaque train/validation boundary metadata (ATLAS does not read data).
    #[serde(default)]
    pub partition_metadata: serde_json::Value,
    /// Resource/policy budgets.
    #[serde(default)]
    pub budgets: Budgets,
    /// Deterministic seed.
    #[serde(default)]
    pub seed: Option<u64>,
    /// Reproducibility metadata (free-form).
    #[serde(default)]
    pub reproducibility: serde_json::Value,
    /// Idempotency key.
    #[serde(default)]
    pub idempotency_key: Option<String>,
}

fn contract_version() -> String {
    CONTRACT_VERSION.to_string()
}

/// Convergence status of an optimization run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Convergence {
    /// Proven optimal (exact method).
    Optimal,
    /// Converged to a local/heuristic optimum.
    Converged,
    /// Stopped at an iteration/budget limit.
    BudgetExhausted,
    /// Failed.
    Failed,
}

/// A point on the optimization trajectory.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TrajectoryPoint {
    /// Iteration index.
    pub iter: u64,
    /// Best objective value so far (in the request's sense).
    pub objective: f64,
    /// L2 norm of the gradient at this iteration, when the algorithm genuinely
    /// computes one (e.g. the QAOA parameter-shift path). `None`/omitted for
    /// derivative-free methods (Nelder–Mead, exact, greedy).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gradient_norm: Option<f64>,
}

/// A per-constraint satisfaction record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConstraintReport {
    /// Constraint name.
    pub name: String,
    /// Whether satisfied.
    pub satisfied: bool,
    /// Detail.
    pub detail: String,
}

/// The optimization result (§6). Distinguishes numerical correctness,
/// optimization quality, and downstream predictive performance (which ATLAS
/// does NOT measure — that is the caller's responsibility).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimizationResult {
    /// Contract version.
    pub contract: String,
    /// Workload family.
    pub workload: OptimizationKind,
    /// Algorithm actually used.
    pub selected_algorithm: String,
    /// Why that algorithm was selected.
    pub selection_rationale: String,
    /// Candidate solution (free-form; e.g. selected indices, weights).
    pub solution: serde_json::Value,
    /// Objective value (in the request's sense).
    pub objective_value: f64,
    /// Whether all hard constraints are satisfied.
    pub constraints_satisfied: bool,
    /// Per-constraint detail.
    pub constraint_reports: Vec<ConstraintReport>,
    /// Convergence status.
    pub convergence: Convergence,
    /// Optimization trajectory (bounded).
    pub trajectory: Vec<TrajectoryPoint>,
    /// Optimality gap vs an exact reference, if available (0.0 = matched exact).
    pub optimality_gap: Option<f64>,
    /// Runtime (ms).
    pub runtime_ms: u64,
    /// Backend identity.
    pub backend: String,
    /// External cost — always 0.0.
    pub cost_usd: f64,
    /// Honest provenance.
    pub provenance: String,
    /// Explicit note separating numerical correctness / optimization quality /
    /// (unmeasured) predictive performance.
    pub qualification_note: String,
    /// Final/best parameter vector, when the algorithm optimizes a continuous
    /// parameter vector (e.g. QAOA angles). `None`/omitted otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_params: Option<Vec<f64>>,
    /// Why the run terminated (e.g. `gradient_converged`, `max_steps_reached`,
    /// `exact_enumeration_complete`), when the algorithm reports it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub termination_reason: Option<String>,
}
