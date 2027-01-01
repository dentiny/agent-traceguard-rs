//! External agent rollout format adapters normalizing provider-specific JSON
//! payloads into `traceguard-core`'s universal [`traceguard_core::Trajectory`] IR.
//!
//! Each supported source format is gated behind a dedicated Cargo feature
//! (`openai`, `anthropic`).

#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub mod adapter;
#[cfg(feature = "anthropic")]
pub mod anthropic;
#[cfg(feature = "openai")]
pub mod openai;

pub use adapter::TrajectoryAdapter;
#[cfg(feature = "anthropic")]
pub use anthropic::{AnthropicAdapter, AnthropicAdapterConfig};
#[cfg(feature = "openai")]
pub use openai::{OpenAiAdapter, OpenAiAdapterConfig};
