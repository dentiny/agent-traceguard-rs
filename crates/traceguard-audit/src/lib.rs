//! Anti-gaming and reward-hacking audit rules for agent trajectories.

#![deny(missing_docs)]

pub mod extract;
pub mod oracle_snooping;
pub mod test_tampering;

pub use extract::{
    PipelineCommand, ShellCommand, ShellRedirection, ShellSegment, ToolCallExtractor,
};
pub use oracle_snooping::{OracleSnoopingRule, OracleTargetMatcher};
pub use test_tampering::{ProtectedPathMatcher, TestTamperingRule};
