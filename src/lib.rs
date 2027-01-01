//! Fast agent trajectory auditing, denoising, and loss-mask supervision
//! contract validation in Rust.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub mod pipeline;

pub use pipeline::{PipelineConfig, PipelineSummary, TraceGuardPipeline};
pub use traceguard_audit as audit;
pub use traceguard_audit::{
    AuditEngine, AuditSummary, CustomPatternConfig, CustomPatternRule, CustomRuleSpec,
    LeakageSignature, LeakageSignatureCatalog, OracleSnoopingRule, OracleTargetMatcher,
    PatternTarget, PipelineCommand, ProtectedPathMatcher, RewardHackMatcher, RewardHackPattern,
    RewardHackingRule, ShellCommand, ShellRedirection, ShellSegment, TestTamperingRule,
    ToolCallExtractor, VerifierLeakageRule,
};
pub use traceguard_contract as contract;
pub use traceguard_contract::{
    LossMaskConfig, LossMaskContract, LossMaskReport, LossMaskSample, LossMaskViolation,
    SupervisedNoiseConfig, SupervisedNoiseDetector, SupervisedNoiseReport,
    SupervisedNoiseViolation, LOSS_MASK_RULE_ID, SUPERVISED_NOISE_RULE_ID,
};
pub use traceguard_core as core;
pub use traceguard_core::{
    strip_verifier_fields, strip_verifier_fields_from_value, AuditFinding, AuditReport, AuditRule,
    BatchSummary, Finding, Result, Role, RuleId, RuleTransform, Severity, Step, StripOutcome,
    ToolCall, TraceError, Trajectory, TrajectoryMetrics, TrajectoryTransform, VerifierStripper,
};
pub use traceguard_denoise as denoise;
pub use traceguard_denoise::{
    BloatAction, BloatDiagnostics, BloatKind, ControlTokenAction, ControlTokenCatalog,
    ControlTokenConfig, ControlTokenGuard, CredentialAction, CredentialCatalog, CredentialGuard,
    CredentialGuardConfig, CredentialPattern, DenoiseEngine, DenoiseSummary, LogBloatCleaner,
    LogBloatConfig, LoopDetector, LoopDetectorConfig, ToolContractConfig, ToolContractValidator,
    CREDENTIAL_FLAGGED_KEY,
};
