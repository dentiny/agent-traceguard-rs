//! Core data model and error types for `traceguard`.

#![deny(missing_docs)]

pub mod error;
pub mod trajectory;

pub use error::{Result, TraceError};
pub use trajectory::{Role, Step, ToolCall, Trajectory, TrajectoryMetrics};
