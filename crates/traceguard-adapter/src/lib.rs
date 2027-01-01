//! Feature-gated external agent rollout format adapters normalizing external
//! JSON payloads into `traceguard-core`'s universal [`traceguard_core::Trajectory`] IR.
//!
//! Each supported source format is gated behind its own Cargo feature:
//! - `atif` (**enabled by default**): Agent Trajectory Interchange Format (Harbor / Terminal-Bench)
//! - `openai`: OpenAI Chat Completions / SFT JSONL
//! - `anthropic`: Anthropic Messages API JSONL
//! - `all`: enables every format adapter

#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub mod adapter;
#[cfg(feature = "anthropic")]
pub mod anthropic;
#[cfg(feature = "atif")]
pub mod atif;
#[cfg(any(feature = "atif", feature = "openai", feature = "anthropic"))]
pub(crate) mod common;
#[cfg(feature = "openai")]
pub mod openai;

pub use adapter::{AdapterConfig, TrajectoryAdapter};
#[cfg(feature = "anthropic")]
pub use anthropic::{AnthropicAdapter, AnthropicAdapterConfig};
#[cfg(feature = "atif")]
pub use atif::{AtifAdapter, AtifAdapterConfig};
#[cfg(feature = "openai")]
pub use openai::{OpenAiAdapter, OpenAiAdapterConfig};
