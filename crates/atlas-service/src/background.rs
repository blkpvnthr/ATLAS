//! Service-level background-observation scheduler (CP7.1 §6).
//!
//! A single, service-wide tokio task that — **only when explicitly enabled via
//! the environment** — periodically submits small, bounded, DETERMINISTIC
//! scientific demonstration workloads through the SAME [`AppState::submit`]
//! pipeline as user runs, so they appear in `/runs` and stream over WebSocket
//! exactly like any other run. The catalog rotates through GHZ, Bell, QFT,
//! Grover, a small QAOA circuit, and a small classical QUBO (ring MaxCut) — all
//! ≤ 8 qubits / tiny, with fixed seeds and reproducible parameters.
//!
//! ## Policy (DISABLED BY DEFAULT)
//! Autonomous background computation is OFF unless `ATLAS_BACKGROUND_OBSERVATION`
//! is set to a truthy value (`1`/`true`/`yes`/`on`). When off, no task is
//! spawned and service behavior is byte-identical to a build without this
//! module. Zero external cost is preserved (the same $0 fail-closed pipeline).
//!
//! ## Resource-awareness (yield to higher-priority work)
//! A background run is submitted ONLY when the service is idle enough:
//! `available_slots > 0` AND `queued == 0` AND no prior background run is still
//! in flight (see [`gate`]). At most ONE background run is in flight at a time,
//! on a bounded cadence ([`BackgroundConfig::interval_ms`]), optionally capped
//! by [`BackgroundConfig::max_runs`] — after which recorded runs are replayed by
//! the frontend rather than recomputed. If resources are insufficient on a tick,
//! the scheduler simply defers to the next tick.
//!
//! ## Provenance marker (frontend contract)
//! Every background run's stored request JSON carries `"origin":
//! "background_observation"` at the top level (plus the normal `algorithm`
//! field), so the frontend can label these runs "BACKGROUND COMPUTATION" and
//! never mistake them for user or financial workloads. These are scientific
//! demonstrations — never represented as financial optimization.

use std::time::Duration;

use serde_json::{json, Value};

use atlas_optimize::{
    Budgets, Objective, ObjectiveSense, OptimizationKind, OptimizationRequest, CONTRACT_VERSION,
};

use crate::model::ExperimentRequest;
use crate::runtime::{AppState, ExecKind};

/// The mandatory top-level request marker for background-observation runs. The
/// frontend keys off `record.request.origin == ORIGIN_MARKER`.
pub const ORIGIN_MARKER: &str = "background_observation";

/// Number of distinct workloads in the rotating demonstration catalog.
pub const CATALOG_LEN: usize = 6;

/// Default cadence between background submission attempts (ms).
pub const DEFAULT_INTERVAL_MS: u64 = 5_000;

/// Resource-aware gating predicate (pure, for testability).
///
/// Returns `true` iff it is safe to submit a background run right now: a worker
/// slot is free, the admission queue is empty, and no earlier background run is
/// still in flight. Background work always yields to user/priority work.
#[must_use]
pub fn gate(available_slots: usize, queued: usize, background_in_flight: bool) -> bool {
    available_slots > 0 && queued == 0 && !background_in_flight
}

/// Inserts the mandatory `origin` marker (and, if absent, a generic `algorithm`
/// label) into a serialized request object. A non-object value is returned
/// unchanged (defensive; serialization of the request types always yields an
/// object).
fn with_origin(mut request_json: Value, algorithm: &str) -> Value {
    if let Value::Object(map) = &mut request_json {
        map.insert("origin".to_string(), json!(ORIGIN_MARKER));
        map.entry("algorithm")
            .or_insert_with(|| json!(algorithm));
    }
    request_json
}

/// Builds a deterministic quantum-experiment background workload: the stored
/// request JSON (with the origin marker) and the matching [`ExecKind`].
fn experiment_workload(
    algorithm: &str,
    qubits: usize,
    params: Value,
    seed: u64,
) -> (&'static str, Value, ExecKind) {
    // shots = 0 ⇒ exact analytic probabilities (no sampling) ⇒ fully
    // deterministic. A fixed seed is still recorded for reproducibility.
    let req = ExperimentRequest {
        algorithm: algorithm.to_string(),
        qubits,
        params: params.clone(),
        backend: Some("native".to_string()),
        representation: Some("exact_statevector".to_string()),
        precision: None,
        seed: Some(seed),
        shots: Some(0),
        record_layers: true,
        idempotency_key: None,
    };
    let request_json = with_origin(serde_json::to_value(&req).unwrap_or(Value::Null), algorithm);
    let exec = ExecKind::Experiment {
        algorithm: algorithm.to_string(),
        qubits,
        params,
        backend: "native".to_string(),
        representation: "exact_statevector".to_string(),
        shots: 0,
        seed: Some(seed),
    };
    ("experiment", request_json, exec)
}

/// Builds the small classical QUBO background workload: a 4-node ring MaxCut.
/// This is a deterministic scientific positive control (known optimum = 4 cut
/// edges) — explicitly NOT a financial optimization.
fn qubo_ring_maxcut_workload() -> (&'static str, Value, ExecKind) {
    // Ring MaxCut on 4 nodes as a QUBO: maximize Σ_edges (x_i + x_j − 2 x_i x_j).
    // Each node has degree 2 ⇒ linear coefficient 2; each edge contributes a
    // −2 quadratic penalty. Edges: (0,1),(1,2),(2,3),(0,3).
    let linear = vec![2.0, 2.0, 2.0, 2.0];
    let quadratic = vec![
        (0usize, 1usize, -2.0),
        (1, 2, -2.0),
        (2, 3, -2.0),
        (0, 3, -2.0),
    ];
    let req = OptimizationRequest {
        contract: CONTRACT_VERSION.to_string(),
        workload: OptimizationKind::ResourceOptimization,
        experiment_id: Some("background-maxcut-ring-4".to_string()),
        objective: Objective::Qubo {
            linear,
            quadratic,
            sense: ObjectiveSense::Maximize,
        },
        permitted_algorithms: Vec::new(),
        input_fingerprint: None,
        dataset_fingerprint: None,
        partition_metadata: Value::Null,
        budgets: Budgets::default(),
        seed: Some(7),
        reproducibility: json!({
            "demo": "ring_maxcut",
            "nodes": 4,
            "note": "scientific background-observation demonstration; NOT financial",
        }),
        idempotency_key: None,
    };
    let request_json = with_origin(serde_json::to_value(&req).unwrap_or(Value::Null), "qubo");
    let exec = ExecKind::Optimization(Box::new(req));
    ("optimization", request_json, exec)
}

/// Builds the catalog workload at `index` (modulo [`CATALOG_LEN`]). Deterministic:
/// the same index always yields the same request JSON and execution spec.
///
/// Returns `(kind_label, request_json, exec)` where `kind_label` is the same
/// `"experiment"` / `"optimization"` label user submissions use, so background
/// runs flow through [`AppState::submit`] identically.
#[must_use]
pub fn build_workload(index: usize) -> (&'static str, Value, ExecKind) {
    match index % CATALOG_LEN {
        0 => experiment_workload("ghz", 3, json!({}), 0xA710_0001),
        1 => experiment_workload("bell", 2, json!({}), 0xA710_0002),
        2 => experiment_workload("qft", 3, json!({}), 0xA710_0003),
        3 => experiment_workload("grover", 2, json!({ "marked": 3 }), 0xA710_0004),
        4 => experiment_workload("qaoa", 4, json!({ "gamma": 0.8, "beta": 0.4 }), 0xA710_0005),
        _ => qubo_ring_maxcut_workload(),
    }
}

/// Background-scheduler configuration (resolved from the environment).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackgroundConfig {
    /// Whether the scheduler runs at all. DISABLED BY DEFAULT.
    pub enabled: bool,
    /// Cadence between submission attempts (ms).
    pub interval_ms: u64,
    /// Maximum number of background runs to create (0 ⇒ unbounded; recorded runs
    /// are replayed by the frontend once created).
    pub max_runs: u64,
}

impl BackgroundConfig {
    /// Reads configuration from the process environment:
    /// - `ATLAS_BACKGROUND_OBSERVATION` — enable (truthy: `1`/`true`/`yes`/`on`).
    /// - `ATLAS_BACKGROUND_INTERVAL_MS` — cadence (default [`DEFAULT_INTERVAL_MS`]).
    /// - `ATLAS_BACKGROUND_MAX_RUNS` — cap on created runs (default 0 = unbounded).
    #[must_use]
    pub fn from_env() -> Self {
        Self::parse(
            std::env::var("ATLAS_BACKGROUND_OBSERVATION").ok().as_deref(),
            std::env::var("ATLAS_BACKGROUND_INTERVAL_MS").ok().as_deref(),
            std::env::var("ATLAS_BACKGROUND_MAX_RUNS").ok().as_deref(),
        )
    }

    /// Pure parser (testable without touching process env). Disabled unless the
    /// enable flag is explicitly truthy; a non-positive / unparsable interval
    /// falls back to the default; an unparsable cap is treated as unbounded.
    #[must_use]
    pub fn parse(
        enabled: Option<&str>,
        interval_ms: Option<&str>,
        max_runs: Option<&str>,
    ) -> Self {
        let enabled = matches!(
            enabled.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
            Some("1" | "true" | "yes" | "on")
        );
        let interval_ms = interval_ms
            .and_then(|s| s.trim().parse::<u64>().ok())
            .filter(|&ms| ms > 0)
            .unwrap_or(DEFAULT_INTERVAL_MS);
        let max_runs = max_runs
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(0);
        Self {
            enabled,
            interval_ms,
            max_runs,
        }
    }
}

/// Spawns the service-level background scheduler iff `cfg.enabled`.
///
/// Returns `Some(handle)` when the task was spawned, or `None` when the feature
/// is disabled (the default). Exactly one scheduler exists per service process;
/// call this once at startup.
#[must_use]
pub fn spawn(state: AppState, cfg: BackgroundConfig) -> Option<tokio::task::JoinHandle<()>> {
    if !cfg.enabled {
        return None;
    }
    Some(tokio::spawn(async move {
        run_loop(state, cfg).await;
    }))
}

/// The scheduler loop: on each tick, defer unless the resource gate permits a
/// submission, then submit the next catalog workload (at most one in flight).
async fn run_loop(state: AppState, cfg: BackgroundConfig) {
    let interval = Duration::from_millis(cfg.interval_ms);
    let mut index: usize = 0;
    let mut created: u64 = 0;
    let mut last_run_id: Option<String> = None;

    loop {
        tokio::time::sleep(interval).await;

        // AVOID unnecessary repeated computation: once enough recorded
        // demonstrations exist, stop recomputing and let the frontend replay.
        if cfg.max_runs > 0 && created >= cfg.max_runs {
            break;
        }

        // At most ONE background run in flight: a prior non-terminal background
        // run blocks a new submission this tick.
        let background_in_flight = last_run_id
            .as_deref()
            .and_then(|id| state.get(id))
            .map(|rec| !rec.status.is_terminal())
            .unwrap_or(false);

        // RESOURCE-AWARE: yield to user/priority work; defer on a busy service.
        if !gate(
            state.available_slots(),
            state.queued_len(),
            background_in_flight,
        ) {
            continue;
        }

        let (kind_label, request_json, exec) = build_workload(index);
        index = index.wrapping_add(1);
        // No idempotency key: each cadence that passes the gate records a fresh
        // demonstration run (bounded by the gate + the optional run cap).
        let id = state.submit(kind_label, request_json, None, exec);
        last_run_id = Some(id);
        created += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_is_deterministic() {
        // Same index ⇒ identical stored request JSON on every build (fixed seeds
        // + reproducible params). ExecKind is not comparable, but the request
        // JSON fully captures the workload's observable parameters.
        for i in 0..CATALOG_LEN {
            let (label_a, json_a, _) = build_workload(i);
            let (label_b, json_b, _) = build_workload(i);
            assert_eq!(label_a, label_b, "kind label stable at index {i}");
            assert_eq!(json_a, json_b, "request JSON stable at index {i}");
        }
        // Rotation wraps deterministically.
        let (_, first, _) = build_workload(0);
        let (_, wrapped, _) = build_workload(CATALOG_LEN);
        assert_eq!(first, wrapped, "index wraps modulo CATALOG_LEN");
    }

    #[test]
    fn every_workload_carries_origin_and_algorithm() {
        // The mandatory frontend contract: every background run's request JSON
        // has the origin marker at the top level plus a narratable algorithm id.
        let mut algorithms = Vec::new();
        for i in 0..CATALOG_LEN {
            let (_, request_json, _) = build_workload(i);
            assert_eq!(
                request_json.get("origin").and_then(Value::as_str),
                Some(ORIGIN_MARKER),
                "origin marker present at index {i}"
            );
            let algorithm = request_json
                .get("algorithm")
                .and_then(Value::as_str)
                .unwrap_or_else(|| panic!("algorithm field present at index {i}"));
            assert!(!algorithm.is_empty(), "algorithm non-empty at index {i}");
            algorithms.push(algorithm.to_string());
        }
        // The documented scientific catalog is present.
        for want in ["ghz", "bell", "qft", "grover", "qaoa", "qubo"] {
            assert!(
                algorithms.iter().any(|a| a == want),
                "catalog includes {want} (got {algorithms:?})"
            );
        }
    }

    #[test]
    fn qubo_workload_is_not_financial() {
        // The classical QUBO demo is a declared scientific objective; it must not
        // be labeled as any financial / dataset-bearing workload.
        let (label, request_json, _) = build_workload(5);
        assert_eq!(label, "optimization");
        assert_eq!(request_json["algorithm"], json!("qubo"));
        assert_eq!(request_json["origin"], json!(ORIGIN_MARKER));
        // Generic objective: a direct QUBO, no caller dataset fingerprint.
        assert!(request_json["objective"]["type"] == json!("qubo"));
        assert!(request_json["dataset_fingerprint"].is_null());
    }

    #[test]
    fn gate_requires_idle_service_and_no_inflight() {
        // Permit only when a slot is free, the queue is empty, and nothing is in flight.
        assert!(gate(1, 0, false), "idle service with a free slot submits");
        assert!(gate(4, 0, false), "multiple free slots submits");
        // Any single condition failing defers the tick.
        assert!(!gate(0, 0, false), "no free slot ⇒ defer");
        assert!(!gate(1, 1, false), "non-empty queue ⇒ defer");
        assert!(!gate(1, 0, true), "background already in flight ⇒ defer");
        assert!(!gate(0, 3, true), "fully busy ⇒ defer");
    }

    #[test]
    fn disabled_by_default() {
        // Unset enable flag ⇒ disabled, regardless of other vars.
        let cfg = BackgroundConfig::parse(None, Some("100"), Some("3"));
        assert!(!cfg.enabled, "feature is OFF unless explicitly enabled");

        // A disabled config never spawns a task (and needs no tokio runtime).
        let state = AppState::new(crate::runtime::Config::default());
        assert!(
            spawn(state, cfg).is_none(),
            "disabled config spawns no scheduler"
        );

        // Falsey / unknown values stay disabled.
        for v in ["0", "false", "no", "off", "", "maybe"] {
            assert!(
                !BackgroundConfig::parse(Some(v), None, None).enabled,
                "{v:?} must not enable the scheduler"
            );
        }
    }

    #[test]
    fn enabled_parses_truthy_values_and_defaults() {
        for v in ["1", "true", "TRUE", "Yes", "on", " on "] {
            assert!(
                BackgroundConfig::parse(Some(v), None, None).enabled,
                "{v:?} must enable the scheduler"
            );
        }
        // Default interval when absent / invalid / non-positive.
        assert_eq!(
            BackgroundConfig::parse(Some("1"), None, None).interval_ms,
            DEFAULT_INTERVAL_MS
        );
        assert_eq!(
            BackgroundConfig::parse(Some("1"), Some("oops"), None).interval_ms,
            DEFAULT_INTERVAL_MS
        );
        assert_eq!(
            BackgroundConfig::parse(Some("1"), Some("0"), None).interval_ms,
            DEFAULT_INTERVAL_MS
        );
        assert_eq!(
            BackgroundConfig::parse(Some("1"), Some("250"), None).interval_ms,
            250
        );
        // Run cap parses; unbounded by default.
        assert_eq!(BackgroundConfig::parse(Some("1"), None, None).max_runs, 0);
        assert_eq!(
            BackgroundConfig::parse(Some("1"), None, Some("12")).max_runs,
            12
        );
    }
}
