//! Core data model, error types, fail-closed verifier field stripping,
//! non-destructive audit reports, and extensible traits for `traceguard`.

#![deny(missing_docs)]

pub mod error;
pub mod report;
pub mod traits;
pub mod trajectory;
pub mod verifier;

pub use error::{Result, TraceError};
pub use report::{AuditFinding, AuditReport, Finding, RuleId, Severity};
pub use traits::{AuditRule, TrajectoryTransform};
pub use trajectory::{Role, Step, ToolCall, Trajectory, TrajectoryMetrics};
pub use verifier::{
    strip_verifier_fields, strip_verifier_fields_from_value, StripOutcome, VerifierStripper,
};
