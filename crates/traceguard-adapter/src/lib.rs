//! External agent rollout format adapters normalizing provider-specific JSON
//! payloads into `traceguard-core`'s universal [`traceguard_core::Trajectory`] IR.
//!
//! Each supported source format is gated behind a dedicated Cargo feature
//! (starting with `openai`).

#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub mod adapter;
#[cfg(feature = "openai")]
pub mod openai;

pub use adapter::TrajectoryAdapter;
#[cfg(feature = "openai")]
pub use openai::{OpenAiAdapter, OpenAiAdapterConfig};
