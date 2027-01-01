//! Trajectory denoising, structural validation, and safety guardrails.

#![deny(missing_docs)]

pub mod loop_detector;
pub mod tool_contract;

pub use loop_detector::{LoopDetector, LoopDetectorConfig};
pub use tool_contract::{ToolContractConfig, ToolContractValidator};
