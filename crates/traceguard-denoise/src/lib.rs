//! Trajectory denoising, structural validation, and safety guardrails.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub mod control_tokens;
pub mod credentials;
pub mod engine;
pub mod log_bloat;
pub mod loop_detector;
pub(crate) mod text_norm;
pub mod tool_contract;

pub use control_tokens::{
    ControlTokenAction, ControlTokenCatalog, ControlTokenConfig, ControlTokenGuard,
};
pub use credentials::{
    CredentialAction, CredentialCatalog, CredentialGuard, CredentialGuardConfig, CredentialPattern,
    CREDENTIAL_FLAGGED_KEY,
};
pub use engine::{DenoiseEngine, DenoiseSummary};
pub use log_bloat::{BloatAction, BloatDiagnostics, BloatKind, LogBloatCleaner, LogBloatConfig};
pub use loop_detector::{LoopDetector, LoopDetectorConfig};
pub use tool_contract::{ToolContractConfig, ToolContractValidator};
