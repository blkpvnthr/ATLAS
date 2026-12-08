//! # atlas-optimize
//!
//! Generalized, **domain-independent** optimization workloads (Phase A). This
//! crate defines the versioned, transport-independent [`contract`] that both the
//! HTTP service and any local-IPC connector (e.g. C-Engine) consume, plus the
//! solver implementations:
//!
//! - [`feature_selection`] — subset selection as a QUBO (relevance / redundancy /
//!   cost / cardinality / mandatory / excluded / group ≤ constraints).
//! - [`temporal`] — generic discrete/continuous/conditional search-space
//!   optimization (observation windows, lookbacks, horizons, dims, hyperparams).
//! - [`solver`] — adaptive classical algorithm selection (exact / greedy /
//!   simulated annealing) + the top-level [`solver::solve`] entry, expert-weight
//!   simplex QP, and registered synthetic positive-control benchmarks.
//!
//! ATLAS receives already-computed coefficients / declared objectives and returns
//! a solution + evidence. It never accesses raw datasets or evaluation data, and
//! it never executes caller-supplied code. External execution cost is always
//! $0.00.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod continuous;
pub mod contract;
pub mod feature_selection;
pub mod multi_objective;
pub mod solver;
pub mod temporal;

pub use contract::{
    Budgets, Convergence, ExpertWeightSpec, FeatureSelectionSpec, GroupConstraint, Objective,
    ObjectiveSense, OptimizationKind, OptimizationRequest, OptimizationResult, CONTRACT_VERSION,
};
pub use solver::solve;
