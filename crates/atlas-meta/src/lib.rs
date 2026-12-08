//! # atlas-meta
//!
//! ATLAS autonomous computational meta-optimization (M5). ATLAS evolves from a
//! multi-framework quantum algorithm engine into a system that dynamically
//! **characterizes** workloads, models **capability/resource** requirements,
//! performs **stochastic performance inference**, optimizes **execution
//! strategies** across multiple objectives under hard constraints, persists
//! tiered **evidence**, and closes an adaptive **feedback loop** that improves
//! future decisions.
//!
//! - [`characterize`] (M5.1): workload feature extraction + classification.
//! - [`capability`] (M5.2): resource estimation + hard compatibility.
//! - [`perf`] (M5.4): empirical performance inference with uncertainty.
//! - [`strategy`] (M5.5): multi-objective optimization (Pareto, risk-aware).
//! - [`memory`] (M5.7): Bronze/Silver/Gold evidence tiers with gated promotion.
//! - [`engine`] (M5.3 + M5.8): adaptive selection + the execution feedback loop.
//! - [`experiment`] (§15): adaptive-vs-fixed comparison with regret/calibration.
//!
//! Scientific integrity: performance scores never override hard constraints
//! (compatibility, resource, authorization); classically-preferable workloads are
//! not forced onto quantum; Gold knowledge requires explicit, traceable evidence.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod capability;
pub mod characterize;
pub mod engine;
pub mod experiment;
pub mod memory;
pub mod perf;
pub mod stats;
pub mod strategy;

pub use capability::{compatible, compatible_algorithms, estimate, ResourceEstimate};
pub use characterize::{Characterize, DescribedWorkload, WorkloadClass, WorkloadFeatures};
pub use engine::{ExecutionObservation, Executor, MetaDecision, MetaEngine};
pub use experiment::{compare_adaptive_vs_fixed, ComparisonReport, TrialResult};
pub use memory::{EvidenceRecord, EvidenceStore, PromotionCriteria, Tier};
pub use perf::{EmpiricalStat, PerformanceStore, Prediction};
pub use stats::{t_crit_95, SampleSeries};
pub use strategy::{
    optimize, pareto_front, ExecutionStrategy, HardConstraints, Objectives, OptimizationOutcome,
    Rejection, Weights,
};
