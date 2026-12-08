# ATLAS service — reproducible Linux ARM64 (aarch64) image (§8).
# Metal is macOS-only and target-gated out of the Cargo graph on Linux, so this
# is a pure CPU build (native Rust statevector + Rayon; density-matrix; MPS).
# Framework backends (qiskit/cirq/pennylane) are OPTIONAL via the Python bridge.
# External execution budget: $0.00. Build for arm64:
#   docker buildx build --platform linux/arm64 -t atlas-service:local -f deploy/Dockerfile .

# ---- builder ----
FROM --platform=linux/arm64 rust:1.100-bookworm AS builder
WORKDIR /build
COPY . .
RUN cargo build --release -p atlas-service --locked

# ---- runtime ----
FROM --platform=linux/arm64 debian:bookworm-slim AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --create-home --uid 10001 atlas \
    && mkdir -p /var/lib/atlas /etc/atlas \
    && chown -R atlas:atlas /var/lib/atlas /etc/atlas
COPY --from=builder /build/target/release/atlas-serve /usr/local/bin/atlas-serve
USER atlas
WORKDIR /var/lib/atlas

# Fail-closed defaults: loopback bind; a real deployment MUST set ATLAS_API_TOKEN
# and front the service with an authenticating gateway (never public + tokenless).
ENV ATLAS_BIND=0.0.0.0:8099 \
    ATLAS_MAX_CONCURRENCY=4 \
    ATLAS_MAX_QUEUE=64
# ATLAS_API_TOKEN is REQUIRED for a non-loopback bind (the binary refuses to
# start on 0.0.0.0 without it). Pass at runtime: -e ATLAS_API_TOKEN=...

EXPOSE 8099
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8099/api/v1/health || exit 1

ENTRYPOINT ["/usr/local/bin/atlas-serve"]
