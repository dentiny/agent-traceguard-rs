//! Object-safe adapter trait and shared configuration for converting external
//! rollout schemas into [`Trajectory`].

use serde::{Deserialize, Serialize};
use serde_json::Value;
use traceguard_core::{Result, Trajectory};

/// Shared serializable configuration for [`TrajectoryAdapter`] implementations.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdapterConfig {
    /// Fallback trajectory identifier when no `session_id` / `id` / `trajectory_id`
    /// / `task_id` field is present (default: `"unnamed"`).
    pub default_id: String,
    /// Preserve nested `metadata` / `extra` objects and unknown top-level keys in
    /// `Trajectory::metadata` so downstream `VerifierStripper` can detect leaked
    /// keys fail-closed (default: `true`).
    pub preserve_metadata: bool,
}

impl Default for AdapterConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl AdapterConfig {
    /// Creates an [`AdapterConfig`] with recommended defaults (`default_id = "unnamed"`,
    /// `preserve_metadata = true`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            default_id: "unnamed".to_string(),
            preserve_metadata: true,
        }
    }

    /// Sets the fallback trajectory identifier.
    #[must_use]
    pub fn with_default_id(mut self, id: impl Into<String>) -> Self {
        self.default_id = id.into();
        self
    }

    /// Controls whether metadata and extra top-level keys are preserved in
    /// `Trajectory::metadata`.
    #[must_use]
    pub fn with_preserve_metadata(mut self, preserve: bool) -> Self {
        self.preserve_metadata = preserve;
        self
    }
}

/// Object-safe, thread-safe format adapter normalizing an external agent rollout
/// JSON payload into `traceguard-core`'s [`Trajectory`] IR.
pub trait TrajectoryAdapter: Send + Sync {
    /// Stable format identifier (for example, `"atif"`, `"openai"`, or `"anthropic"`).
    fn format_name(&self) -> &'static str;

    /// Parses a pre-deserialized JSON [`Value`] into a [`Trajectory`].
    fn parse_value(&self, value: &Value) -> Result<Trajectory>;

    /// Parses a raw JSON string into a [`Trajectory`].
    fn parse_json_str(&self, json: &str) -> Result<Trajectory> {
        let value: Value = serde_json::from_str(json)?;
        self.parse_value(&value)
    }
}
