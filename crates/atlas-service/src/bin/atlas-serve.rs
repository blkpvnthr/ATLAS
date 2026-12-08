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
    let cors_origins: Vec<String> = std::env::var("ATLAS_CORS_ORIGINS")
        .ok()
        .map(|s| {
            s.split(',')
                .map(|o| o.trim().to_string())
                .filter(|o| !o.is_empty())
                .collect()
        })
        .unwrap_or_default();

    let is_loopback = addr.starts_with("127.0.0.1:")
        || addr.starts_with("localhost:")
        || addr.starts_with("[::1]:");

    // Fail-closed posture: refuse to bind a non-loopback interface without a
    // configured shared token (never trust-any-bearer on a public interface).
    if api_token.is_none() && !is_loopback {
        eprintln!(
            "refusing to bind non-loopback {addr} without ATLAS_API_TOKEN (set a token or run behind an authenticating gateway on loopback)"
        );
        std::process::exit(2);
    }

    // Loopback dev mode (present-bearer trusted) only when no token is set.
    let dev_mode = api_token.is_none() && is_loopback;

    let auth = if api_token.is_some() {
        "shared-token auth"
    } else {
        "loopback dev mode (present-bearer trusted)"
    };
    let cfg = Config {
        max_concurrency,
        max_queue,
        api_token,
        dev_mode,
        cors_origins,
    };

    eprintln!("ATLAS service listening on http://{addr} (external budget $0.00; {auth}; sensitive endpoints never open)");
    if let Err(e) = serve(&addr, cfg).await {
        eprintln!("atlas-serve error: {e}");
        std::process::exit(1);
    }
}
