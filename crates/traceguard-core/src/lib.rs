//! Core data model, error types, non-destructive audit reports, and extensible
//! traits for `traceguard`.

#![deny(missing_docs)]

pub mod error;
pub mod report;
pub mod traits;
pub mod trajectory;

pub use error::{Result, TraceError};
pub use report::{AuditFinding, AuditReport, Finding, Severity};
pub use traits::{AuditRule, TrajectoryTransform};
pub use trajectory::{Role, Step, ToolCall, Trajectory, TrajectoryMetrics};
