//! Unified error type for the ATLAS engine.

use thiserror::Error;

/// Errors raised across ATLAS subsystems.
///
/// A single error enum keeps error handling uniform across the optimization,
/// quantum, algorithm, twin, telemetry, and experiment layers.
#[derive(Debug, Error)]
pub enum AtlasError {
    /// A problem/contract was constructed with inconsistent dimensions.
    #[error("dimension mismatch: {context} (expected {expected}, got {actual})")]
    Dimension {
        /// Human-readable description of what was being validated.
        context: String,
        /// Expected size.
        expected: usize,
        /// Actual size.
        actual: usize,
    },

    /// A variable or qubit index was out of range.
    #[error("index {index} out of range (num = {num})")]
    IndexOutOfRange {
        /// Offending index.
        index: usize,
        /// Valid count (`index` must be `< num`).
        num: usize,
    },

    /// A quantum resource limit (e.g. statevector memory budget) was exceeded.
    #[error("resource limit exceeded: {resource} requires {required} but budget is {budget}")]
    ResourceLimitExceeded {
        /// Which resource was exhausted.
        resource: String,
        /// Amount required by the request.
        required: u64,
        /// Configured budget.
        budget: u64,
    },

    /// A numerical invariant was violated (e.g. a statevector lost normalization).
    #[error("numerical invariant violated: {0}")]
    Numerical(String),

    /// An invalid configuration or argument was supplied.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    /// Serialization / deserialization failure in the provenance layer.
    #[error("serialization error: {0}")]
    Serialization(String),

    /// I/O failure in the experiment persistence layer.
    #[error("io error: {0}")]
    Io(String),
}

/// Convenience result alias.
pub type Result<T> = std::result::Result<T, AtlasError>;
