//! Versioned HTTP API + WebSocket event gateway (M10 §5–§7).
//!
//! All routes are under `/api/v1`. Discovery/health are public; execution,
//! run data, cancellation, telemetry, and the event stream require a bearer
//! token (presence always; exact match when a shared token is configured) —
//! there are no unauthenticated sensitive endpoints. The service WRAPS the
//! engine; it never recomputes any mathematics in this layer.

use axum::{
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        Path, Query, State,
    },
    http::{
        header::{AUTHORIZATION, CONTENT_TYPE},
        HeaderMap, HeaderValue, Method, StatusCode,
    },
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use futures_util::SinkExt;
use serde::Deserialize;
use serde_json::{json, Value};
use tower_http::cors::CorsLayer;

use crate::discovery;
use crate::model::ExperimentRequest;
use crate::runtime::{AppState, ExecKind};

/// Builds the service router with all routes and CORS.
pub fn build_router(state: AppState) -> Router {
    // Explicit CORS allowlist (never `Any` origin alongside authenticated
    // routes): only the configured GLACIAL origins, GET/POST, auth + json.
    let origins: Vec<HeaderValue> = state
        .cors_origins()
        .iter()
        .filter_map(|o| o.parse::<HeaderValue>().ok())
        .collect();
    let cors = CorsLayer::new()
        .allow_origin(origins)
        .allow_methods([Method::GET, Method::POST])
        .allow_headers([AUTHORIZATION, CONTENT_TYPE]);
    Router::new()
        .route(
            "/api/v1/health",
            get(|| async { Json(discovery::health()) }),
        )
        .route(
            "/api/v1/version",
            get(|| async { Json(discovery::version()) }),
        )
        .route(
            "/api/v1/algorithms",
            get(|| async { Json(discovery::algorithms()) }),
        )
        .route(
            "/api/v1/backends",
            get(|| async { Json(discovery::backends()) }),
        )
        .route(
            "/api/v1/hardware",
            get(|| async { Json(discovery::hardware()) }),
        )
        .route(
            "/api/v1/representations",
            get(|| async { Json(discovery::representations()) }),
        )
        .route(
            "/api/v1/claims",
            get(|| async { Json(discovery::claims()) }),
        )
        .route(
            "/api/v1/optimize/capabilities",
            get(|| async { Json(discovery::optimization_capabilities()) }),
        )
        .route("/api/v1/telemetry", get(telemetry))
        .route("/api/v1/ws-ticket", post(ws_ticket))
        .route("/api/v1/experiments", post(submit_experiment))
        .route("/api/v1/experiments/validate", post(validate_experiment))
        .route("/api/v1/optimize", post(submit_optimization))
        .route("/api/v1/compute/kernel", post(compute_kernel))
        .route("/api/v1/compute/variational", post(compute_variational))
        .route("/api/v1/runs", get(list_runs))
        .route("/api/v1/runs/{id}", get(get_run))
        .route("/api/v1/runs/{id}/cancel", post(cancel_run))
        .route("/api/v1/runs/{id}/events", get(ws_events))
        .layer(cors)
        .with_state(state)
}

fn bearer(headers: &HeaderMap) -> Option<String> {
    headers
        .get(axum::http::header::AUTHORIZATION)?
        .to_str()
        .ok()?
        .strip_prefix("Bearer ")
        .map(|s| s.to_string())
}

fn unauthorized() -> Response {
    (
        StatusCode::UNAUTHORIZED,
        Json(json!({ "code": "unauthorized", "message": "bearer token required" })),
    )
        .into_response()
}

/// Guard for sensitive endpoints.
fn guard(headers: &HeaderMap, state: &AppState) -> Result<(), Response> {
    if state.check_auth(bearer(headers).as_deref()) {
        Ok(())
    } else {
        Err(unauthorized())
    }
}

async fn telemetry(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Err(r) = guard(&headers, &state) {
        return r;
    }
    Json(state.telemetry()).into_response()
}

/// Mints a short-lived single-use WebSocket ticket (authenticated). Browsers
/// cannot set WS headers, so the ticket — not the bearer token — travels in the
/// upgrade URL, keeping the long-lived token out of logs/history.
async fn ws_ticket(State(state): State<AppState>, headers: HeaderMap) -> Response {
    if let Err(r) = guard(&headers, &state) {
        return r;
    }
    Json(json!({ "ticket": state.mint_ws_ticket(), "ttl_s": 30 })).into_response()
}

async fn submit_experiment(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<ExperimentRequest>,
) -> Response {
    if let Err(r) = guard(&headers, &state) {
        return r;
    }
    // Validate up front so obvious errors are REJECTED synchronously.
    if let Err(e) = crate::engine::build_circuit(&req.algorithm, req.qubits, &req.params) {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "code": e.code, "message": e.message })),
        )
            .into_response();
    }
    let request_json = serde_json::to_value(&req).unwrap_or(Value::Null);
    let exec = ExecKind::Experiment {
        algorithm: req.algorithm.clone(),
        qubits: req.qubits,
        params: req.params.clone(),
        backend: req.backend.clone().unwrap_or_else(|| "native".into()),
        representation: req
            .representation
            .clone()
            .unwrap_or_else(|| "exact_statevector".into()),
        shots: req.shots.unwrap_or(0),
        seed: req.seed,
    };
    let id = state.submit(
        "experiment",
        request_json,
        req.idempotency_key.clone(),
        exec,
    );
    (
        StatusCode::ACCEPTED,
        Json(json!({ "run_id": id, "status": "submitted" })),
    )
        .into_response()
}

async fn validate_experiment(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<ExperimentRequest>,
) -> Response {
    if let Err(r) = guard(&headers, &state) {
        return r;
    }
    match crate::engine::build_circuit(&req.algorithm, req.qubits, &req.params) {
        Ok(c) => Json(json!({
            "valid": true,
            "n_qubits": c.n_qubits,
            "gate_count": c.gates.len(),
        }))
        .into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "valid": false, "code": e.code, "message": e.message })),
        )
            .into_response(),
    }
}

async fn submit_optimization(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<atlas_optimize::OptimizationRequest>,
) -> Response {
    if let Err(r) = guard(&headers, &state) {
        return r;
    }
    // Zero-cost policy: reject any nonzero external spend request up front.
    if req.budgets.external_spend_usd != 0.0 {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "code": "nonzero_budget", "message": "external_spend_usd must be 0.0 (zero-cost policy)" })),
        )
            .into_response();
    }
    let request_json = serde_json::to_value(&req).unwrap_or(Value::Null);
    let key = req.idempotency_key.clone();
    let id = state.submit(
        "optimization",
        request_json,
        key,
        ExecKind::Optimization(Box::new(req)),
    );
    (
        StatusCode::ACCEPTED,
        Json(json!({ "run_id": id, "status": "submitted" })),
    )
        .into_response()
}

#[derive(Debug, Deserialize)]
struct KernelReq {
    data: Vec<Vec<f64>>,
    #[serde(default)]
    reps: Option<usize>,
}

async fn compute_kernel(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<KernelReq>,
) -> Response {
    if let Err(r) = guard(&headers, &state) {
        return r;
    }
    match crate::compute::quantum_kernel_compute(&req.data, req.reps.unwrap_or(2)) {
        Ok(v) => Json(v).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "code": e.code, "message": e.message })),
        )
            .into_response(),
    }
}

#[derive(Debug, Deserialize)]
struct VariationalReq {
    n: usize,
    terms: Value,
    #[serde(default)]
    layers: Option<usize>,
    #[serde(default)]
    iters: Option<usize>,
}

async fn compute_variational(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<VariationalReq>,
) -> Response {
    if let Err(r) = guard(&headers, &state) {
        return r;
    }
    match crate::compute::variational_compute(
        req.n,
        &req.terms,
        req.layers.unwrap_or(2),
        req.iters.unwrap_or(400),
    ) {
        Ok(v) => Json(v).into_response(),
        Err(e) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "code": e.code, "message": e.message })),
        )
            .into_response(),
    }
}

#[derive(Debug, Deserialize)]
struct ListQuery {
    #[serde(default = "default_limit")]
    limit: usize,
}
fn default_limit() -> usize {
    50
}

async fn list_runs(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<ListQuery>,
) -> Response {
    if let Err(r) = guard(&headers, &state) {
        return r;
    }
    Json(json!({ "runs": state.list(q.limit.min(500)) })).into_response()
}

async fn get_run(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if let Err(r) = guard(&headers, &state) {
        return r;
    }
    match state.get(&id) {
        Some(rec) => Json(rec).into_response(),
        None => (
            StatusCode::NOT_FOUND,
            Json(json!({ "code": "not_found", "message": "no such run" })),
        )
            .into_response(),
    }
}

async fn cancel_run(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Response {
    if let Err(r) = guard(&headers, &state) {
        return r;
    }
    let ok = state.cancel(&id);
    Json(json!({ "run_id": id, "cancellation_requested": ok })).into_response()
}

#[derive(Debug, Deserialize)]
struct WsQuery {
    /// Single-use ticket from `POST /ws-ticket` (preferred; safe in URLs).
    #[serde(default)]
    ticket: Option<String>,
    /// Raw bearer in the URL — accepted ONLY in loopback dev mode.
    #[serde(default)]
    token: Option<String>,
}

async fn ws_events(
    ws: WebSocketUpgrade,
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Query(q): Query<WsQuery>,
) -> Response {
    // Preferred: a single-use ticket (keeps the long-lived token out of URLs/
    // logs). Also accept a bearer *header* (non-browser clients). The raw
    // `?token=` query is honored only in loopback dev mode.
    let authed = q
        .ticket
        .as_deref()
        .is_some_and(|t| state.consume_ws_ticket(t))
        || state.check_auth(bearer(&headers).as_deref())
        || (state.dev_mode() && state.check_auth(q.token.as_deref()));
    if !authed {
        return unauthorized();
    }
    ws.on_upgrade(move |socket| ws_loop(socket, state, id))
}

async fn ws_loop(mut socket: WebSocket, state: AppState, run_id: String) {
    let (replay, mut rx) = state.hub().subscribe(&run_id);
    for ev in replay {
        if send_event(&mut socket, &ev).await.is_err() {
            return;
        }
        if is_terminal_event(&ev) {
            let _ = socket.close().await;
            return;
        }
    }
    loop {
        match rx.recv().await {
            Ok(ev) => {
                if send_event(&mut socket, &ev).await.is_err() {
                    return;
                }
                if is_terminal_event(&ev) {
                    let _ = socket.close().await;
                    return;
                }
            }
            Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
            Err(tokio::sync::broadcast::error::RecvError::Closed) => return,
        }
    }
}

async fn send_event(socket: &mut WebSocket, ev: &crate::model::Event) -> Result<(), ()> {
    let text = serde_json::to_string(ev).map_err(|_| ())?;
    socket
        .send(Message::Text(text.into()))
        .await
        .map_err(|_| ())
}

fn is_terminal_event(ev: &crate::model::Event) -> bool {
    if ev.kind == "completed" || ev.kind == "error" {
        return true;
    }
    if ev.kind == "status" {
        if let Some(s) = ev.payload.get("status").and_then(|v| v.as_str()) {
            return matches!(s, "completed" | "failed" | "cancelled" | "rejected");
        }
    }
    false
}
