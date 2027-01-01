//! Anti-gaming and reward-hacking audit rules for agent trajectories.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub mod custom_pattern;
pub mod engine;
pub mod extract;
pub mod oracle_snooping;
pub mod reward_hacking;
pub mod test_tampering;
pub mod verifier_leakage;

pub use custom_pattern::{CustomPatternConfig, CustomPatternRule, CustomRuleSpec, PatternTarget};
pub use engine::{AuditEngine, AuditSummary};
pub use extract::{
    PipelineCommand, ShellCommand, ShellRedirection, ShellSegment, ToolCallExtractor,
};
pub use oracle_snooping::{OracleSnoopingRule, OracleTargetMatcher};
pub use reward_hacking::{RewardHackMatcher, RewardHackPattern, RewardHackingRule};
pub use test_tampering::{ProtectedPathMatcher, TestTamperingRule};
pub use verifier_leakage::{LeakageSignature, LeakageSignatureCatalog, VerifierLeakageRule};
