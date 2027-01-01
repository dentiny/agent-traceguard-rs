//! Zero-copy token-level supervision and loss-mask contract validation.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub mod loss_mask;
pub mod noise;

pub use loss_mask::{
    LossMaskConfig, LossMaskContract, LossMaskReport, LossMaskSample, LossMaskViolation,
    LOSS_MASK_RULE_ID,
};
pub use noise::{
    SupervisedNoiseConfig, SupervisedNoiseDetector, SupervisedNoiseReport,
    SupervisedNoiseViolation, SUPERVISED_NOISE_RULE_ID,
};
