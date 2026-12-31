//! Fast agent trajectory auditing, denoising, loss-mask contract validation,
//! and Best-Fit Decreasing (BFD) sequence packing in Rust.

pub use traceguard_core as core;
pub use traceguard_core::{
    AuditFinding, AuditReport, AuditRule, Finding, Result, Role, Severity, Step, ToolCall,
    TraceError, Trajectory, TrajectoryMetrics, TrajectoryTransform,
};
