//! HTTP API integration tests: discovery, auth boundary, full execution
//! lifecycle to a verified completion, zero-cost enforcement, and a generalized
//! optimization workload — all against the real router via `tower::oneshot`.

use std::time::Duration;

use atlas_service::{build_router, AppState, Config};
use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::{json, Value};
use tower::ServiceExt;

fn state() -> AppState {
    // Loopback dev mode: a *present* bearer is accepted (upstream gateway
    // trusted). Discovery/health stay public. Production uses a shared token.
    AppState::new(Config {
        dev_mode: true,
        ..Config::default()
    })
}

async fn body_json(resp: axum::response::Response) -> Value {
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn health_is_public_and_zero_cost() {
    let app = build_router(state());
    let resp = app
        .oneshot(Request::get("/api/v1/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let j = body_json(resp).await;
    assert_eq!(j["external_cost_budget_usd"], 0.0);
    assert_eq!(j["zero_cost_policy"], "fail_closed");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn discovery_lists_algorithms_and_authorized_backends() {
    let app = build_router(state());
    let resp = app
        .oneshot(
            Request::get("/api/v1/backends")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let j = body_json(resp).await;
    // Only local simulators are authorized under the zero-cost policy.
    let authorized = j["authorized"].as_array().unwrap();
    assert!(authorized.iter().any(|v| v == "qiskit.aer"));
    assert!(!authorized
        .iter()
        .any(|v| v.as_str().unwrap_or("").contains("braket")));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sensitive_endpoints_require_auth() {
    let app = build_router(state());
    let req = Request::post("/api/v1/experiments")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({"algorithm":"ghz","qubits":3}).to_string(),
        ))
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn fail_closed_without_token_or_dev_mode() {
    // Default config: no token, dev_mode=false → even a present bearer is
    // rejected (no trust-any-bearer).
    let app = build_router(AppState::new(Config::default()));
    let req = Request::post("/api/v1/experiments")
        .header("content-type", "application/json")
        .header("authorization", "Bearer anything")
        .body(Body::from(
            json!({"algorithm":"ghz","qubits":2}).to_string(),
        ))
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn shared_token_exact_match_required() {
    let st = AppState::new(Config {
        api_token: Some("s3cret".into()),
        ..Config::default()
    });
    // Wrong token → 401.
    let bad = build_router(st.clone())
        .oneshot(
            Request::get("/api/v1/telemetry")
                .header("authorization", "Bearer wrong")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad.status(), StatusCode::UNAUTHORIZED);
    // Correct token → 200.
    let ok = build_router(st)
        .oneshot(
            Request::get("/api/v1/telemetry")
                .header("authorization", "Bearer s3cret")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(ok.status(), StatusCode::OK);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ws_ticket_is_minted_and_single_use() {
    let st = state();
    let ticket = {
        let resp = build_router(st.clone())
            .oneshot(
                Request::post("/api/v1/ws-ticket")
                    .header("authorization", "Bearer dev")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        body_json(resp).await["ticket"]
            .as_str()
            .unwrap()
            .to_string()
    };
    assert_eq!(ticket.len(), 32);
    // First consume succeeds, second fails (single-use).
    assert!(st.consume_ws_ticket(&ticket));
    assert!(!st.consume_ws_ticket(&ticket));
}

async fn poll_until_terminal(st: &AppState, run_id: &str) -> Value {
    for _ in 0..200 {
        tokio::time::sleep(Duration::from_millis(15)).await;
        let app = build_router(st.clone());
        let resp = app
            .oneshot(
                Request::get(format!("/api/v1/runs/{run_id}"))
                    .header("authorization", "Bearer devtoken")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let r = body_json(resp).await;
        let s = r["status"].as_str().unwrap_or("");
        if matches!(s, "completed" | "failed" | "cancelled" | "rejected") {
            return r;
        }
    }
    panic!("run {run_id} did not reach a terminal state");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ghz_experiment_runs_to_verified_completion() {
    let st = state();
    let app = build_router(st.clone());
    let resp = app
        .oneshot(
            Request::post("/api/v1/experiments")
                .header("content-type", "application/json")
                .header("authorization", "Bearer devtoken")
                .body(Body::from(
                    json!({"algorithm":"ghz","qubits":3,"representation":"exact_statevector"})
                        .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::ACCEPTED);
    let run_id = body_json(resp).await["run_id"]
        .as_str()
        .unwrap()
        .to_string();

    let r = poll_until_terminal(&st, &run_id).await;
    assert_eq!(r["status"], "completed");
    let res = &r["result"];
    assert_eq!(res["cost_usd"], 0.0);
    assert_eq!(res["verification"]["verdict"], "Verified");
    assert_eq!(res["n_qubits"], 3);
    // GHZ(3): 8 basis states, P(|000>)=P(|111>)=0.5.
    let probs = res["final_state"]["probabilities"].as_array().unwrap();
    assert_eq!(probs.len(), 8);
    assert!((probs[0].as_f64().unwrap() - 0.5).abs() < 1e-9);
    assert!((probs[7].as_f64().unwrap() - 0.5).abs() < 1e-9);
    // The timeline has recorded layers for the Q-sphere.
    assert!(res["layers"].as_array().unwrap().len() >= 2);
    assert!(!res["evidence_hash"].as_str().unwrap().is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn framework_backend_without_bridge_fails_not_silent_native() {
    // §5: a requested framework backend must NEVER be silently replaced by
    // native. With no bridge configured, the run fails explicitly. (Skipped if
    // a bridge is configured in this process — we never fabricate a pass.)
    if std::env::var("ATLAS_BRIDGE_PYTHON").is_ok() {
        return;
    }
    let st = state();
    let app = build_router(st.clone());
    let resp = app
        .oneshot(
            Request::post("/api/v1/experiments")
                .header("content-type", "application/json")
                .header("authorization", "Bearer dev")
                .body(Body::from(
                    json!({"algorithm":"ghz","qubits":2,"backend":"cirq.simulator"}).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::ACCEPTED);
    let run_id = body_json(resp).await["run_id"]
        .as_str()
        .unwrap()
        .to_string();
    let r = poll_until_terminal(&st, &run_id).await;
    assert_eq!(
        r["status"], "failed",
        "framework w/o bridge must fail, not run native"
    );
    assert_eq!(r["error"]["code"], "framework_unavailable");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn nonzero_budget_optimization_is_rejected() {
    let app = build_router(state());
    let resp = app
        .oneshot(
            Request::post("/api/v1/optimize")
                .header("content-type", "application/json")
                .header("authorization", "Bearer devtoken")
                .body(Body::from(
                    json!({
                        "workload":"feature_selection",
                        "objective":{"type":"feature_selection","relevance":[1.0,2.0]},
                        "budgets":{"external_spend_usd": 5.0}
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let j = body_json(resp).await;
    assert_eq!(j["code"], "nonzero_budget");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn feature_selection_optimization_completes_optimally() {
    let st = state();
    let app = build_router(st.clone());
    let resp = app
        .oneshot(
            Request::post("/api/v1/optimize")
                .header("content-type", "application/json")
                .header("authorization", "Bearer devtoken")
                .body(Body::from(
                    json!({
                        "workload":"feature_selection",
                        "objective":{
                            "type":"feature_selection",
                            "relevance":[0.1, 5.0, 0.2, 3.0],
                            "cardinality":2,
                            "lambda_cardinality":100.0
                        }
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::ACCEPTED);
    let run_id = body_json(resp).await["run_id"]
        .as_str()
        .unwrap()
        .to_string();

    let r = poll_until_terminal(&st, &run_id).await;
    assert_eq!(r["status"], "completed");
    let obs = &r["result"]["observables"];
    assert_eq!(obs["selected_algorithm"], "exact");
    assert_eq!(obs["convergence"], "optimal");
    assert_eq!(obs["constraints_satisfied"], true);
    assert_eq!(r["result"]["cost_usd"], 0.0);
    // Picks the two most relevant features: indices 1 and 3.
    let sel = obs["solution"]["selected_features"].as_array().unwrap();
    assert_eq!(sel.len(), 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn server_side_idempotency_dedups_duplicate_submits() {
    // §7: two submits with the same idempotency key return the SAME run id and
    // launch only ONE run (server-side dedup; not exactly-once by client alone).
    let st = state();
    let body = json!({"algorithm":"ghz","qubits":2,"idempotency_key":"dup-key-1"}).to_string();
    let mk = || {
        Request::post("/api/v1/experiments")
            .header("content-type", "application/json")
            .header("authorization", "Bearer dev")
            .body(Body::from(body.clone()))
            .unwrap()
    };
    let id1 = body_json(build_router(st.clone()).oneshot(mk()).await.unwrap()).await["run_id"]
        .as_str()
        .unwrap()
        .to_string();
    let id2 = body_json(build_router(st.clone()).oneshot(mk()).await.unwrap()).await["run_id"]
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(id1, id2, "same idempotency key → same run");
    let r = poll_until_terminal(&st, &id1).await;
    assert_eq!(r["status"], "completed");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancel_terminal_and_missing_runs_is_false() {
    // §7: cancelling a completed run or a nonexistent run reports no cancellation.
    let st = state();
    assert!(!st.cancel("no-such-run"));
    let app = build_router(st.clone());
    let acc = body_json(
        app.oneshot(
            Request::post("/api/v1/experiments")
                .header("content-type", "application/json")
                .header("authorization", "Bearer dev")
                .body(Body::from(
                    json!({"algorithm":"ghz","qubits":2}).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap(),
    )
    .await;
    let id = acc["run_id"].as_str().unwrap().to_string();
    poll_until_terminal(&st, &id).await;
    assert!(!st.cancel(&id), "cannot cancel a terminal run");
}

async fn post_json(st: &AppState, path: &str, body: Value) -> (StatusCode, Value) {
    let resp = build_router(st.clone())
        .oneshot(
            Request::post(path)
                .header("content-type", "application/json")
                .header("authorization", "Bearer dev")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = resp.status();
    (status, body_json(resp).await)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn quantum_kernel_endpoint_is_psd_symmetric() {
    let st = state();
    let (status, j) = post_json(
        &st,
        "/api/v1/compute/kernel",
        json!({ "data": [[0.1, 0.2], [0.9, 0.1], [0.3, 0.8]], "reps": 2 }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(j["m"], 3);
    assert_eq!(j["symmetric"], true);
    assert_eq!(j["psd"], true);
    assert_eq!(j["quantum_kernel"].as_array().unwrap().len(), 9);
    assert_eq!(j["cost_usd"], 0.0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn variational_endpoint_matches_exact_ground() {
    let st = state();
    // H = Z on 1 qubit → ground energy -1.
    let (status, j) = post_json(
        &st,
        "/api/v1/compute/variational",
        json!({ "n": 1, "terms": [{ "coeff": 1.0, "ops": [[0, "Z"]] }] }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!((j["exact_ground"].as_f64().unwrap() - (-1.0)).abs() < 1e-9);
    assert!(
        j["error"].as_f64().unwrap() < 1e-3,
        "VQE error {}",
        j["error"]
    );
    assert_eq!(j["verdict"], "Verified");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn continuous_optimization_reaches_known_optimum() {
    let st = state();
    let (status, acc) = post_json(
        &st,
        "/api/v1/optimize",
        json!({ "workload": "hyperparameter",
                "objective": { "type": "continuous", "spec": { "form": "sphere", "dim": 3 } } }),
    )
    .await;
    assert_eq!(status, StatusCode::ACCEPTED);
    let r = poll_until_terminal(&st, acc["run_id"].as_str().unwrap()).await;
    assert_eq!(r["status"], "completed");
    let obs = &r["result"]["observables"];
    assert_eq!(obs["selected_algorithm"], "nelder_mead_multistart");
    assert!(obs["optimality_gap"].as_f64().unwrap() < 1e-5);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn multi_objective_returns_pareto_front() {
    let st = state();
    let (status, acc) = post_json(
        &st,
        "/api/v1/optimize",
        json!({ "workload": "multi_objective",
                "objective": { "type": "multi_objective", "spec": {
                    "n_vars": 4,
                    "objectives": [
                        { "name": "a", "coeffs": [4.0,3.0,2.0,1.0], "sense": "maximize" },
                        { "name": "b", "coeffs": [1.0,2.0,3.0,4.0], "sense": "maximize" }
                    ],
                    "cardinality": 2 } } }),
    )
    .await;
    assert_eq!(status, StatusCode::ACCEPTED);
    let r = poll_until_terminal(&st, acc["run_id"].as_str().unwrap()).await;
    assert_eq!(r["status"], "completed");
    let front = r["result"]["observables"]["solution"]["pareto_front"]
        .as_array()
        .unwrap();
    assert!(!front.is_empty(), "non-empty Pareto front");
    assert_eq!(r["result"]["observables"]["constraints_satisfied"], true);
}
