//! Error and result types shared across `traceguard` crates.

use thiserror::Error;

/// Unified error type for trajectory parsing, auditing, contract validation,
/// and sequence packing.
#[derive(Debug, Error)]
pub enum TraceError {
    /// Underlying filesystem or stream I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON serialization or deserialization failure.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    /// Input trajectory or batch violated expected schema invariants.
    #[error("invalid schema: {0}")]
    InvalidSchema(String),

    /// Caller supplied invalid rule, cleaner, or pipeline configuration.
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),

    /// Loss-mask or supervision contract validation error.
    #[error("contract violation: {0}")]
    ContractViolation(String),

    /// Sequence packing constraint error (for example, an oversized sample).
    #[error("packing error: {0}")]
    PackingError(String),
}

/// Convenience result alias using [`TraceError`].
pub type Result<T> = std::result::Result<T, TraceError>;
