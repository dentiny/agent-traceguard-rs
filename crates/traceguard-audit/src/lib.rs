//! Anti-gaming and reward-hacking audit rules for agent trajectories.

#![deny(missing_docs)]

pub mod extract;
pub mod test_tampering;

pub use extract::{
    PipelineCommand, ShellCommand, ShellRedirection, ShellSegment, ToolCallExtractor,
};
pub use test_tampering::{ProtectedPathMatcher, TestTamperingRule};
