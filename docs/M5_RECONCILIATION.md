# ATLAS — Independent M5 Reconciliation Report

**Date:** 2026-12-07 · **Host:** aarch64-apple-darwin, Rust 1.100.1, Python 3.11.8.

## 1. Integrity
- `atlas-m5-checkpoint` → `2568fd8` = HEAD. Working tree CLEAN. All prior branches (`m0-m3-foundation`, `m4-algorithms`, `main`) and tags (`atlas-m0-baseline`, `atlas-m3-checkpoint`, `atlas-m4-checkpoint`, `atlas-m4.1-checkpoint`, `atlas-m5-checkpoint`) preserved.
- `cargo fmt --check` ✓ · `cargo clippy --workspace --all-targets -D warnings` ✓ · `cargo test --workspace` **113 passed, 0 failed** ✓.
- Live multi-framework integration: **6 tests pass** (QAOA/QFT/QPE cross-framework, Grover n=4 cross-framework, adjoint==param-shift==native).
- Bronze/Silver/Gold promotion implementation inspected; Gold gated by explicit criteria (verified by tests).

## 2. Backend-execution-path audit (as required)

**Finding (reproduced, honest):** the M5 `RealExecutor` in `meta_demo.rs` dispatches on `strategy.algorithm` and **ignores `strategy.backend`** — it always runs the native Rust algorithm. Therefore:

- The **selected backend identity did NOT correspond to actual differentiated backend execution** in the real-executor demo.
- The reported `selection_accuracy ≈ 0.25` and `regret ≈ 0.01–0.04 ms` are an artifact of this: with no genuine per-backend latency difference, "best backend in hindsight" is wall-clock noise, so regret is at the noise floor and exact-argmin accuracy is near chance.

This is precisely the disconnect M5.1.2 requires correcting. It was already documented in `docs/M5_REPORT.md §8`; this reconciliation confirms it by source audit (`match strategy.algorithm.as_str()`, no `strategy.backend` branch) and reproduction (`regret ≈ 0.011 ms`).

**Genuine adaptive learning** is nonetheless demonstrated by the deterministic synthetic-executor test (`adaptive_converges_to_low_regret`), where backends *do* differ and the engine converges to low regret / high accuracy. The learning machinery is correct; what was missing is real per-backend execution signal.

## 3. Verdict & plan
M5 is verified and reproducible. The one honest gap — selected-backend vs actual-execution — is carried into **M5.1.1 (persistent multi-framework workers)** and **M5.1.2 (real adaptive backend execution)** on a new branch `m6-resource` cut from `atlas-m5-checkpoint`. Previous branches/tags are preserved untouched.
