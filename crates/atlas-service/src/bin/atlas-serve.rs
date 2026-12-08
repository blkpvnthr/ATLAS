//! `atlas-serve` — runs the ATLAS HTTP + WebSocket service.
//!
//! Environment:
//! - `ATLAS_BIND` (default `127.0.0.1:8099`) — never bind workers to a public
//!   interface without an authenticating gateway in front.
//! - `ATLAS_API_TOKEN` (optional) — shared bearer token; when unset, a bearer
//!   token must still be present (the upstream GLACIAL gateway authenticates it).
//! - `ATLAS_MAX_CONCURRENCY` (default 4), `ATLAS_MAX_QUEUE` (default 64).

use atlas_service::{serve, Config};

#[tokio::main]
async fn main() {
    let addr = std::env::var("ATLAS_BIND").unwrap_or_else(|_| "127.0.0.1:8099".to_string());
    let api_token = std::env::var("ATLAS_API_TOKEN")
        .ok()
        .filter(|s| !s.is_empty());
    let max_concurrency = std::env::var("ATLAS_MAX_CONCURRENCY")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);
    let max_queue = std::env::var("ATLAS_MAX_QUEUE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);

    let cfg = Config {
        max_concurrency,
        max_queue,
        api_token,
    };

    eprintln!("ATLAS service listening on http://{addr} (external budget $0.00; auth required on sensitive endpoints)");
    if let Err(e) = serve(&addr, cfg).await {
        eprintln!("atlas-serve error: {e}");
        std::process::exit(1);
    }
}
