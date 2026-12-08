//! # atlas-provider
//!
//! Zero-cost quantum provider policy and hardware-readiness contracts (M7 —
//! *Quantum Hardware Readiness and Zero-Cost Provider Integration*).
//!
//! - [`policy`]: a **fail-closed** financial policy — default $0.00 budget,
//!   paid/physical/cloud execution disabled; unknown costs rejected; never a
//!   silent fallback to a billable provider.
//! - [`catalog`]: provider availability classification — local open-source
//!   simulators enabled at $0; Amazon Braket and D-Wave Leap disabled; physical
//!   IBM/Google hardware only via confirmed free allocation (disabled by default).
//! - [`contracts`]: provider-independent execution contracts, capability
//!   discovery, resource estimation, measurement requests, and the single
//!   authorization gate — validated locally with simulator fixtures.
//!
//! ATLAS remains fully operational with only the local providers. No D-Wave
//! dependency is required. Physical execution is never classified verified
//! without genuine authorized hardware results.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod catalog;
pub mod contracts;
pub mod policy;

pub use catalog::{authorized_providers, standard_catalog, Provider};
pub use contracts::{
    authorize_execution, discover_capabilities, estimate_circuit, readiness,
    CircuitResourceEstimate, HardwareCapability, MeasurementRequest, ReadinessReport,
};
pub use policy::{CostClass, CostPolicy, ExecutionCost, ExecutionKind, PolicyRejection};
