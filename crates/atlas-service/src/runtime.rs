//! Execution lifecycle, run store, and the real-time event hub (M10 §6/§7).
//!
//! A bounded worker pool (tokio semaphore) drives each run through the explicit
//! state machine (Submitted → Validating → Queued → Running → Verifying →
//! Completed | Failed | Cancelled | Rejected). Lifecycle + telemetry events are
//! published per-run with monotonic sequence ids and buffered for reconnect
//! replay. Heavy compute runs on `spawn_blocking`; nothing bypasses admission.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::json;
use tokio::sync::{broadcast, Semaphore};

use crate::model::{ApiError, Event, RunRecord, RunResult, RunStatus, SCHEMA_VERSION};

/// Per-run event buffer cap (drop-oldest beyond this).
const EVENT_BUFFER_CAP: usize = 512;
/// Broadcast channel capacity per run.
const BROADCAST_CAP: usize = 256;

/// Service configuration.
#[derive(Debug, Clone)]
pub struct Config {
    /// Max concurrently-executing runs.
    pub max_concurrency: usize,
    /// Max queued (not-yet-terminal) runs before new submits are REJECTED.
    pub max_queue: usize,
    /// Shared bearer token. When `Some`, sensitive endpoints require an exact
    /// `Authorization: Bearer <token>` match. When `None`, they require only
    /// that *some* bearer token is present (upstream GLACIAL/Supabase is trusted
    /// to have authenticated the caller) — but ONLY when [`Config::dev_mode`]
    /// is set. By default (no token, no dev mode) the service is fail-closed.
    pub api_token: Option<String>,
    /// Loopback dev mode: when `api_token` is `None`, a *present* bearer is
    /// accepted (trusting an upstream gateway). Enabled by `atlas-serve` only
    /// for loopback binds; false by default (fail-closed).
    pub dev_mode: bool,
    /// Allowed CORS origins (exact match). Empty ⇒ loopback dev defaults.
    pub cors_origins: Vec<String>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            max_concurrency: 4,
            max_queue: 64,
            api_token: None,
            dev_mode: false,
            cors_origins: Vec::new(),
        }
    }
}

/// Constant-time byte-slice equality (avoids token-compare timing leaks).
fn ct_eq(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

struct RunChannel {
    tx: broadcast::Sender<Event>,
    buffer: Vec<Event>,
    seq: u64,
}

/// The per-run real-time event hub.
#[derive(Default)]
pub struct EventHub {
    channels: Mutex<HashMap<String, RunChannel>>,
}

impl EventHub {
    fn ensure(&self, run_id: &str) {
        let mut g = self.channels.lock().unwrap();
        g.entry(run_id.to_string()).or_insert_with(|| {
            let (tx, _rx) = broadcast::channel(BROADCAST_CAP);
            RunChannel {
                tx,
                buffer: Vec::new(),
                seq: 0,
            }
        });
    }

    /// Publishes a bounded event for a run (assigns the next sequence id).
    pub fn publish(&self, run_id: &str, kind: &str, payload: serde_json::Value) {
        self.ensure(run_id);
        let mut g = self.channels.lock().unwrap();
        let ch = g.get_mut(run_id).unwrap();
        let ev = Event {
            seq: ch.seq,
            run_id: run_id.to_string(),
            ts_ms: now_ms(),
            schema: SCHEMA_VERSION.to_string(),
            kind: kind.to_string(),
            payload,
        };
        ch.seq += 1;
        ch.buffer.push(ev.clone());
        if ch.buffer.len() > EVENT_BUFFER_CAP {
            ch.buffer.remove(0);
        }
        let _ = ch.tx.send(ev); // Err only if no subscribers — fine.
    }

    /// Subscribes to a run: returns the buffered backlog (for replay) and a live
    /// receiver.
    pub fn subscribe(&self, run_id: &str) -> (Vec<Event>, broadcast::Receiver<Event>) {
        self.ensure(run_id);
        let g = self.channels.lock().unwrap();
        let ch = g.get(run_id).unwrap();
        (ch.buffer.clone(), ch.tx.subscribe())
    }
}

/// Unit-ms wall clock.
#[must_use]
pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// What a run executes.
pub enum ExecKind {
    /// A quantum experiment (Observatory).
    Experiment {
        /// Algorithm id.
        algorithm: String,
        /// Qubits.
        qubits: usize,
        /// Params.
        params: serde_json::Value,
        /// Requested backend.
        backend: String,
        /// Requested representation.
        representation: String,
        /// Measurement shots (0 ⇒ exact probabilities only, no sampling).
        shots: u32,
        /// Deterministic measurement seed (None ⇒ engine default).
        seed: Option<u64>,
    },
    /// A generalized optimization workload.
    Optimization(Box<atlas_optimize::OptimizationRequest>),
}

/// Shared service state.
#[derive(Clone)]
pub struct AppState {
    store: Arc<RwLock<HashMap<String, RunRecord>>>,
    order: Arc<RwLock<Vec<String>>>,
    idempotency: Arc<Mutex<HashMap<String, String>>>,
    cancels: Arc<Mutex<HashMap<String, Arc<AtomicBool>>>>,
    ws_tickets: Arc<Mutex<HashMap<String, u64>>>,
    hub: Arc<EventHub>,
    counter: Arc<AtomicU64>,
    sem: Arc<Semaphore>,
    queued: Arc<AtomicU64>,
    cfg: Config,
    /// Persistent system probe for genuine host/process metrics (refreshed on
    /// each telemetry call so CPU usage reflects the inter-poll interval).
    sys: Arc<Mutex<sysinfo::System>>,
    /// This process's PID (for resident-memory lookup); `None` if unavailable.
    pid: Option<sysinfo::Pid>,
    /// Last (unix_ms, total_runs) snapshot, for inter-poll throughput.
    tp_window: Arc<Mutex<Option<(u64, usize)>>>,
}

impl AppState {
    /// New state with the given config.
    #[must_use]
    pub fn new(cfg: Config) -> Self {
        // Prime a system probe so the first CPU reading has a prior baseline.
        let mut sys = sysinfo::System::new();
        sys.refresh_cpu_usage();
        let pid = sysinfo::get_current_pid().ok();
        Self {
            store: Arc::new(RwLock::new(HashMap::new())),
            order: Arc::new(RwLock::new(Vec::new())),
            idempotency: Arc::new(Mutex::new(HashMap::new())),
            cancels: Arc::new(Mutex::new(HashMap::new())),
            ws_tickets: Arc::new(Mutex::new(HashMap::new())),
            hub: Arc::new(EventHub::default()),
            counter: Arc::new(AtomicU64::new(0)),
            sem: Arc::new(Semaphore::new(cfg.max_concurrency)),
            queued: Arc::new(AtomicU64::new(0)),
            cfg,
            sys: Arc::new(Mutex::new(sys)),
            pid,
            tp_window: Arc::new(Mutex::new(None)),
        }
    }

    /// The event hub.
    #[must_use]
    pub fn hub(&self) -> Arc<EventHub> {
        self.hub.clone()
    }

    /// Whether a presented bearer token authorizes a sensitive request.
    ///
    /// Fail-closed: with a configured token, an exact constant-time match is
    /// required. With no configured token, a *present* bearer is accepted ONLY
    /// in loopback dev mode (trusting an upstream gateway); otherwise denied.
    #[must_use]
    pub fn check_auth(&self, bearer: Option<&str>) -> bool {
        match (&self.cfg.api_token, bearer) {
            (Some(expected), Some(got)) => ct_eq(got, expected),
            (Some(_), None) => false,
            (None, Some(_)) => self.cfg.dev_mode,
            (None, None) => false,
        }
    }

    /// Whether loopback dev mode is enabled.
    #[must_use]
    pub fn dev_mode(&self) -> bool {
        self.cfg.dev_mode
    }

    /// Configured CORS origins (loopback dev defaults when unset).
    #[must_use]
    pub fn cors_origins(&self) -> Vec<String> {
        if self.cfg.cors_origins.is_empty() {
            vec![
                "http://localhost:5173".into(),
                "http://127.0.0.1:5173".into(),
            ]
        } else {
            self.cfg.cors_origins.clone()
        }
    }

    /// Mints a short-lived (30s), single-use WebSocket ticket.
    pub fn mint_ws_ticket(&self) -> String {
        let ticket: String = (0..32)
            .map(|_| {
                let n: u8 = rand::random::<u8>() % 16;
                char::from_digit(n as u32, 16).unwrap()
            })
            .collect();
        self.ws_tickets
            .lock()
            .unwrap()
            .insert(ticket.clone(), now_ms() + 30_000);
        ticket
    }

    /// Validates + consumes a WebSocket ticket (single use).
    pub fn consume_ws_ticket(&self, ticket: &str) -> bool {
        let mut g = self.ws_tickets.lock().unwrap();
        // Opportunistically drop expired tickets.
        let now = now_ms();
        g.retain(|_, &mut exp| exp > now);
        matches!(g.remove(ticket), Some(exp) if exp > now)
    }

    fn new_id(&self) -> String {
        let c = self.counter.fetch_add(1, Ordering::SeqCst);
        format!("run-{}-{c}", now_ms())
    }

    /// Fetch a run record.
    pub fn get(&self, run_id: &str) -> Option<RunRecord> {
        self.store.read().unwrap().get(run_id).cloned()
    }

    /// List run records, newest first (bounded).
    #[must_use]
    pub fn list(&self, limit: usize) -> Vec<RunRecord> {
        let store = self.store.read().unwrap();
        let order = self.order.read().unwrap();
        order
            .iter()
            .rev()
            .take(limit)
            .filter_map(|id| store.get(id).cloned())
            .collect()
    }

    /// Currently-available worker slots (resource-aware schedulers gate on this).
    /// Reads the live semaphore without touching the sysinfo/throughput probes
    /// used by [`AppState::telemetry`].
    #[must_use]
    pub fn available_slots(&self) -> usize {
        self.sem.available_permits()
    }

    /// Number of admitted-but-not-yet-running (queued) runs. Mirrors the
    /// `queued` field of [`AppState::telemetry`] without perturbing its probes.
    #[must_use]
    pub fn queued_len(&self) -> usize {
        self.queued.load(Ordering::SeqCst) as usize
    }

    fn insert(&self, rec: RunRecord) {
        let id = rec.run_id.clone();
        self.store.write().unwrap().insert(id.clone(), rec);
        self.order.write().unwrap().push(id);
    }

    fn update<F: FnOnce(&mut RunRecord)>(&self, run_id: &str, f: F) {
        if let Some(rec) = self.store.write().unwrap().get_mut(run_id) {
            f(rec);
            rec.updated_ms = now_ms();
        }
    }

    fn set_status(&self, run_id: &str, status: RunStatus) {
        self.update(run_id, |r| {
            r.status = status;
            if status == RunStatus::Running && r.started_ms.is_none() {
                r.started_ms = Some(now_ms());
            }
            if status.is_terminal() {
                r.completed_ms = Some(now_ms());
            }
        });
        self.hub
            .publish(run_id, "status", json!({ "status": status }));
    }

    /// Request cancellation of a run.
    pub fn cancel(&self, run_id: &str) -> bool {
        if let Some(rec) = self.get(run_id) {
            if rec.status.is_terminal() {
                return false;
            }
        } else {
            return false;
        }
        if let Some(tok) = self.cancels.lock().unwrap().get(run_id) {
            tok.store(true, Ordering::SeqCst);
            return true;
        }
        false
    }

    /// Submit a run. Returns its id (which may be a pre-existing idempotent run
    /// or a REJECTED record if the queue is full).
    pub fn submit(
        &self,
        kind_label: &str,
        request_json: serde_json::Value,
        idempotency_key: Option<String>,
        exec: ExecKind,
    ) -> String {
        // Idempotency: a repeat key returns the same run.
        if let Some(key) = &idempotency_key {
            if let Some(existing) = self.idempotency.lock().unwrap().get(key) {
                return existing.clone();
            }
        }

        let id = self.new_id();
        let now = now_ms();

        // Bounded queue → REJECTED (never silently dropped).
        if self.queued.load(Ordering::SeqCst) as usize >= self.cfg.max_queue {
            let rec = RunRecord {
                run_id: id.clone(),
                kind: kind_label.to_string(),
                status: RunStatus::Rejected,
                request: request_json,
                created_ms: now,
                updated_ms: now,
                started_ms: None,
                completed_ms: Some(now),
                error: Some(ApiError::new(
                    "queue_full",
                    "execution queue is full; retry later",
                )),
                result: None,
            };
            self.insert(rec);
            self.hub
                .publish(&id, "status", json!({ "status": RunStatus::Rejected }));
            return id;
        }

        let rec = RunRecord {
            run_id: id.clone(),
            kind: kind_label.to_string(),
            status: RunStatus::Submitted,
            request: request_json,
            created_ms: now,
            updated_ms: now,
            started_ms: None,
            completed_ms: None,
            error: None,
            result: None,
        };
        self.insert(rec);
        if let Some(key) = idempotency_key {
            self.idempotency.lock().unwrap().insert(key, id.clone());
        }
        let cancel = Arc::new(AtomicBool::new(false));
        self.cancels
            .lock()
            .unwrap()
            .insert(id.clone(), cancel.clone());
        self.queued.fetch_add(1, Ordering::SeqCst);

        let state = self.clone();
        let run_id = id.clone();
        tokio::spawn(async move {
            state.run_worker(run_id, exec, cancel).await;
        });
        id
    }

    async fn run_worker(&self, run_id: String, exec: ExecKind, cancel: Arc<AtomicBool>) {
        self.set_status(&run_id, RunStatus::Validating);
        if cancel.load(Ordering::SeqCst) {
            self.dequeue();
            self.set_status(&run_id, RunStatus::Cancelled);
            return;
        }
        self.set_status(&run_id, RunStatus::Queued);

        let permit = self.sem.clone().acquire_owned().await;
        self.dequeue(); // left the queue; holding a worker slot now
        if cancel.load(Ordering::SeqCst) {
            drop(permit);
            self.set_status(&run_id, RunStatus::Cancelled);
            return;
        }
        self.set_status(&run_id, RunStatus::Running);

        let hub = self.hub.clone();
        let rid = run_id.clone();
        let seq = self.counter.load(Ordering::SeqCst);
        let result: Result<RunResult, ApiError> =
            tokio::task::spawn_blocking(move || execute(exec, &hub, &rid, seq))
                .await
                .unwrap_or_else(|e| Err(ApiError::new("worker_panic", e.to_string())));
        drop(permit);

        if cancel.load(Ordering::SeqCst) {
            self.set_status(&run_id, RunStatus::Cancelled);
            return;
        }

        self.set_status(&run_id, RunStatus::Verifying);
        match result {
            Ok(res) => {
                self.hub.publish(
                    &run_id,
                    "evidence",
                    json!({ "evidence_hash": res.evidence_hash, "cost_usd": res.cost_usd }),
                );
                self.update(&run_id, |r| r.result = Some(res));
                self.set_status(&run_id, RunStatus::Completed);
                self.hub
                    .publish(&run_id, "completed", json!({ "ok": true }));
            }
            Err(e) => {
                self.hub.publish(
                    &run_id,
                    "error",
                    json!({ "code": e.code, "message": e.message }),
                );
                self.update(&run_id, |r| r.error = Some(e));
                self.set_status(&run_id, RunStatus::Failed);
            }
        }
    }

    fn dequeue(&self) {
        // Invariant: incremented once per submit, dequeued exactly once per run.
        if self.queued.load(Ordering::SeqCst) > 0 {
            self.queued.fetch_sub(1, Ordering::SeqCst);
        }
    }

    /// Queue/worker telemetry snapshot, enriched with genuine host/process
    /// resource metrics. Any metric that genuinely cannot be measured is
    /// serialized as `null` (never fabricated).
    #[must_use]
    pub fn telemetry(&self) -> serde_json::Value {
        let (cpu_utilization, process_memory_mb) = self.resource_metrics();
        let throughput = self.throughput_now();
        json!({
            "max_concurrency": self.cfg.max_concurrency,
            "available_slots": self.sem.available_permits(),
            "queued": self.queued.load(Ordering::SeqCst),
            "max_queue": self.cfg.max_queue,
            "total_runs": self.order.read().unwrap().len(),
            // Host-level average CPU utilization over the inter-poll interval,
            // in 0..1 (null if the probe could not produce a finite value).
            "cpu_utilization": cpu_utilization,
            "cpu_scope": "host",
            // This process's resident set size in MiB (null if unavailable).
            "process_memory_mb": process_memory_mb,
            // Run-submission throughput (runs/sec) over the interval since the
            // previous telemetry poll (null on the first poll / zero interval).
            "throughput": throughput,
        })
    }

    /// Genuine (host CPU utilization 0..1, process resident MiB) — each `None`
    /// when the metric cannot be measured. Never fabricated.
    fn resource_metrics(&self) -> (Option<f64>, Option<f64>) {
        let mut sys = self.sys.lock().unwrap();
        sys.refresh_cpu_usage();
        let cpu_pct = f64::from(sys.global_cpu_usage());
        let cpu = if cpu_pct.is_finite() && cpu_pct >= 0.0 {
            Some((cpu_pct / 100.0).clamp(0.0, 1.0))
        } else {
            None
        };
        let mem = self.pid.and_then(|pid| {
            sys.refresh_processes(sysinfo::ProcessesToUpdate::Some(&[pid]), true);
            sys.process(pid).map(|p| p.memory() as f64 / 1_048_576.0)
        });
        (cpu, mem)
    }

    /// Run-submission throughput (runs/sec) over the interval since the previous
    /// telemetry poll. Returns `None` on the first poll or a zero interval; also
    /// records the new snapshot for the next call.
    fn throughput_now(&self) -> Option<f64> {
        let total = self.order.read().unwrap().len();
        let now = now_ms();
        let mut w = self.tp_window.lock().unwrap();
        let out = match *w {
            Some((prev_ms, prev_total)) if now > prev_ms => {
                let dt = (now - prev_ms) as f64 / 1000.0;
                if dt > 0.0 {
                    Some(total.saturating_sub(prev_total) as f64 / dt)
                } else {
                    None
                }
            }
            _ => None,
        };
        *w = Some((now, total));
        out
    }
}

/// Max per-iteration pacing (ms) accepted for Observatory paced streaming. Clamps a caller value
/// so a single run can never hold a worker slot for an unbounded time (admission safety).
const MAX_PACED_MS: u64 = 250;
/// Cap on the number of paced points emitted for one run (longer trajectories are strided).
const MAX_PACED_POINTS: usize = 120;

/// Reads the opt-in Observatory paced-streaming pacing from a request's `partition_metadata`
/// (`{"observatory_stream":{"pacing_ms":N}}`), clamped to `[0, MAX_PACED_MS]`. `None` ⇒ no paced
/// streaming (the default single-batch trajectory event is emitted instead).
fn observatory_stream_pacing(meta: &serde_json::Value) -> Option<u64> {
    let pacing = meta
        .get("observatory_stream")?
        .get("pacing_ms")?
        .as_u64()?;
    Some(pacing.min(MAX_PACED_MS))
}

/// Executes a run (blocking); publishes layer/trajectory events via the hub.
fn execute(exec: ExecKind, hub: &EventHub, run_id: &str, seq: u64) -> Result<RunResult, ApiError> {
    match exec {
        ExecKind::Experiment {
            algorithm,
            qubits,
            params,
            backend,
            representation,
            shots,
            seed,
        } => {
            let emit = |lv: &crate::model::LayerView| {
                hub.publish(
                    run_id,
                    "layer",
                    json!({
                        "index": lv.index,
                        "label": lv.label,
                        "entanglement_entropy": lv.entanglement_entropy,
                        // Bounded: probabilities only for small/top-K states; full
                        // amplitudes are retrieved via the REST run record.
                        "probabilities": if lv.probabilities.len() <= 64 { json!(lv.probabilities) } else { json!(null) },
                        // Global basis indices of retained states (top-K mode only).
                        "basis_indices": lv.basis_indices,
                        "truncated": lv.truncated,
                    }),
                );
            };
            crate::engine::execute_experiment(
                &algorithm,
                qubits,
                &params,
                &backend,
                &representation,
                shots,
                seed,
                seq,
                emit,
            )
        }
        ExecKind::Optimization(req) => {
            let out = atlas_optimize::solve(&req);
            // Opt-in PACED streaming for Observatory live-observation. When the caller sets
            // `partition_metadata.observatory_stream.pacing_ms`, emit the GENUINE trajectory
            // points one-by-one over wall-clock time (so a browser can watch — and PAUSE its
            // view of — a long-running stream while this run stays `Running` and the event
            // sequence advances). The values are the real ATLAS-computed trajectory; only the
            // EMISSION is paced — no computational data is fabricated. Pacing is clamped and the
            // point count is strided so a worker slot is never held unboundedly (admission-safe).
            match observatory_stream_pacing(&req.partition_metadata) {
                Some(pacing_ms) if !out.trajectory.is_empty() => {
                    let pts = &out.trajectory;
                    let stride = pts.len().div_ceil(MAX_PACED_POINTS).max(1);
                    let total = pts.len();
                    for (i, pt) in pts.iter().enumerate().step_by(stride) {
                        hub.publish(
                            run_id,
                            "trajectory",
                            json!({
                                "algorithm": out.selected_algorithm,
                                "iter": pt.iter,
                                "objective": pt.objective,
                                "gradient_norm": pt.gradient_norm,
                                "index": i,
                                "total": total,
                                "paced": true,
                            }),
                        );
                        if pacing_ms > 0 {
                            std::thread::sleep(std::time::Duration::from_millis(pacing_ms));
                        }
                    }
                }
                _ => {
                    // Default: a single batch `trajectory` event carrying the full genuine
                    // trajectory (each point may have a per-iteration gradient_norm; null for
                    // derivative-free methods).
                    hub.publish(
                        run_id,
                        "trajectory",
                        json!({
                            "algorithm": out.selected_algorithm,
                            "objective": out.objective_value,
                            "points": out.trajectory,
                            "best_params": out.best_params,
                            "termination_reason": out.termination_reason,
                        }),
                    );
                }
            }
            Ok(optimization_result_to_run(&out, seq))
        }
    }
}

fn optimization_result_to_run(out: &atlas_optimize::OptimizationResult, seq: u64) -> RunResult {
    use atlas_verify::evidence::EvidenceBuilder;
    let summary = serde_json::to_string(out).unwrap_or_default();
    let pkg = EvidenceBuilder::new("service-optimization", seq)
        .artifact("optimization_result.json", summary.as_bytes())
        .build();
    RunResult {
        n_qubits: 0,
        circuit: crate::model::CircuitView {
            n_qubits: 0,
            gates: vec![],
        },
        requested_backend: "native".into(),
        selected_backend: out.backend.clone(),
        executing_backend: out.backend.clone(),
        requested_representation: "n/a".into(),
        selected_representation: "n/a".into(),
        actual_representation: "n/a".into(),
        precision: "f64".into(),
        layers: vec![],
        final_state: crate::model::StateView {
            amplitudes: vec![],
            probabilities: vec![],
            phases: vec![],
            truncated: true,
            basis_indices: None,
            omitted_probability_mass: None,
        },
        observables: serde_json::to_value(out).unwrap_or(serde_json::Value::Null),
        verification: crate::model::VerificationView {
            method: format!("{} (optimization)", out.selected_algorithm),
            reference: "exact/known-optimum where available".into(),
            error: out.optimality_gap.unwrap_or(f64::NAN),
            verdict: match out.convergence {
                atlas_optimize::Convergence::Optimal => "Verified",
                atlas_optimize::Convergence::Converged => "PartiallyVerified",
                _ => "Inconclusive",
            }
            .into(),
            evaluator: "atlas_local_harness".into(),
            notes: out.qualification_note.clone(),
        },
        cost_usd: out.cost_usd,
        evidence_hash: pkg.content_hash,
        provenance: out.provenance.clone(),
        measurement: None,
        representation_detail: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Asserts a telemetry field is either JSON null or a finite, non-negative
    /// number (never fabricated, never garbage).
    fn null_or_finite_nonneg(v: &serde_json::Value, name: &str) {
        if v.is_null() {
            return;
        }
        let x = v.as_f64().unwrap_or_else(|| panic!("{name} must be a number or null, got {v}"));
        assert!(x.is_finite() && x >= 0.0, "{name} = {x} must be finite & non-negative");
    }

    #[test]
    fn observatory_stream_pacing_parses_and_clamps() {
        // Absent / wrong-shaped metadata ⇒ no paced streaming.
        assert_eq!(observatory_stream_pacing(&json!(null)), None);
        assert_eq!(observatory_stream_pacing(&json!({ "other": 1 })), None);
        assert_eq!(observatory_stream_pacing(&json!({ "observatory_stream": {} })), None);
        // A valid pacing is returned; an excessive one is clamped to the admission cap.
        assert_eq!(
            observatory_stream_pacing(&json!({ "observatory_stream": { "pacing_ms": 100 } })),
            Some(100)
        );
        assert_eq!(
            observatory_stream_pacing(&json!({ "observatory_stream": { "pacing_ms": 10_000 } })),
            Some(MAX_PACED_MS)
        );
        assert_eq!(
            observatory_stream_pacing(&json!({ "observatory_stream": { "pacing_ms": 0 } })),
            Some(0)
        );
    }

    #[test]
    fn telemetry_carries_genuine_resource_fields() {
        let state = AppState::new(Config::default());

        let t1 = state.telemetry();
        // Existing queue/worker fields preserved.
        assert_eq!(t1["max_concurrency"], json!(Config::default().max_concurrency));
        assert!(t1.get("available_slots").is_some());
        assert_eq!(t1["total_runs"], json!(0));

        // New resource fields present and well-formed.
        assert!(t1.get("cpu_utilization").is_some());
        assert!(t1.get("process_memory_mb").is_some());
        assert!(t1.get("throughput").is_some());
        assert_eq!(t1["cpu_scope"], json!("host"));
        null_or_finite_nonneg(&t1["cpu_utilization"], "cpu_utilization");
        null_or_finite_nonneg(&t1["process_memory_mb"], "process_memory_mb");
        null_or_finite_nonneg(&t1["throughput"], "throughput");

        // CPU utilization, when present, is a fraction in 0..=1.
        if let Some(c) = t1["cpu_utilization"].as_f64() {
            assert!((0.0..=1.0).contains(&c), "cpu_utilization {c} out of 0..1");
        }
        // Throughput is null on the first poll (no prior window).
        assert!(t1["throughput"].is_null(), "first poll has no throughput window");

        // A second poll still yields well-formed fields (throughput now derivable).
        let t2 = state.telemetry();
        null_or_finite_nonneg(&t2["throughput"], "throughput (2nd poll)");
    }
}
