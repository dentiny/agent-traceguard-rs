//! Object-safe adapter trait converting external rollout schemas into
//! [`Trajectory`].

use serde_json::Value;
use traceguard_core::{Result, Trajectory};

/// Object-safe, thread-safe format adapter normalizing an external agent rollout
/// JSON payload into `traceguard-core`'s [`Trajectory`] IR.
pub trait TrajectoryAdapter: Send + Sync {
    /// Stable format identifier (for example, `"openai"` or `"anthropic"`).
    fn format_name(&self) -> &'static str;

    /// Parses a pre-deserialized JSON [`Value`] into a [`Trajectory`].
    fn parse_value(&self, value: &Value) -> Result<Trajectory>;

    /// Parses a raw JSON string into a [`Trajectory`].
    fn parse_json_str(&self, json: &str) -> Result<Trajectory> {
        let value: Value = serde_json::from_str(json)?;
        self.parse_value(&value)
    }
}
