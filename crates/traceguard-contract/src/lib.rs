//! Zero-copy token-level supervision and loss-mask contract validation.

#![deny(missing_docs)]

pub mod loss_mask;

pub use loss_mask::{
    LossMaskConfig, LossMaskContract, LossMaskReport, LossMaskSample, LossMaskViolation,
};
