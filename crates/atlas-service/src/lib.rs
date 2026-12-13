//! # atlas-service
//!
//! The ATLAS external service layer (M10): a versioned HTTP API + WebSocket
//! event gateway that **wraps** the existing Rust runtime — algorithms,
//! backends, hardware, the execution lifecycle, generalized optimization
//! workloads ([`atlas_optimize`]), and scientific verification — under the
//! canonical authorization, precision, resource, and zero-cost policies. It
//! never re-implements any engine mathematics.
//!
//! - [`model`] — the HTTP/WS wire contract.
//! - [`discovery`] — capability discovery (read from engine registries).
//! - [`engine`] — quantum-experiment execution + Q-sphere telemetry.
//! - [`runtime`] — lifecycle state machine, bounded worker pool, event hub.
//! - [`http`] — the axum router, handlers, auth, and the WebSocket gateway.
//! - [`background`] — an OPT-IN, resource-aware service-level scheduler that
//!   periodically submits small deterministic scientific demonstration runs
//!   (DISABLED BY DEFAULT; `ATLAS_BACKGROUND_OBSERVATION`).
//!
//! The internal computational layer (persistent workers, native execution,
//! `atlas-interop`) remains usable directly; this crate is the *external*
//! transport, deployable independently.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod background;
pub mod compute;
pub mod discovery;
pub mod engine;
pub mod http;
pub mod model;
pub mod runtime;

pub use background::BackgroundConfig;
pub use http::build_router;
pub use runtime::{AppState, Config};

/// Binds `addr` and serves the ATLAS API until the process exits.
///
/// # Errors
/// Returns an I/O error if the address cannot be bound.
pub async fn serve(addr: &str, cfg: Config) -> std::io::Result<()> {
    let state = AppState::new(cfg);
    // Service-level background-observation scheduler (CP7.1 §6): one task per
    // process, DISABLED BY DEFAULT. Resolved from the environment; when the
    // feature is off (the default), nothing is spawned and behavior is
    // unchanged. See [`background`].
    let _bg = background::spawn(state.clone(), BackgroundConfig::from_env());
    let app = build_router(state);
    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app).await
}
