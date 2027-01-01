//! Trajectory denoising, structural validation, and safety guardrails.

#![deny(missing_docs)]

pub mod loop_detector;

pub use loop_detector::{LoopDetector, LoopDetectorConfig};
