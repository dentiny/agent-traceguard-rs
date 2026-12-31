//! Fast agent trajectory auditing, denoising, loss-mask contract validation,
//! and Best-Fit Decreasing (BFD) sequence packing in Rust.

pub use traceguard_core as core;
pub use traceguard_core::{
    Result, Role, Step, ToolCall, TraceError, Trajectory, TrajectoryMetrics,
};
