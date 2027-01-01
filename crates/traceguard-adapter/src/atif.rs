//! Adapter normalizing ATIF (Agent Trajectory Interchange Format, Harbor /
//! Terminal-Bench) JSON trajectories into [`Trajectory`] IR.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use traceguard_core::{Result, Role, Step, ToolCall, TraceError, Trajectory};

use crate::adapter::TrajectoryAdapter;

/// Configuration controlling [`AtifAdapter`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AtifAdapterConfig {
    /// Fallback trajectory identifier when `session_id` / `id` is missing
    /// (default: `"unnamed"`).
    pub default_id: String,
    /// Copy top-level ATIF metadata (`schema_version`, `agent`, `final_metrics`,
    /// `extra`, and any extra fields) into `Trajectory::metadata` so downstream
    /// `VerifierStripper` can audit them fail-closed (default: `true`).
    pub preserve_metadata: bool,
}

impl Default for AtifAdapterConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl AtifAdapterConfig {
    /// Creates an [`AtifAdapterConfig`] with recommended defaults.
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

    /// Controls whether top-level ATIF metadata and extra fields are preserved
    /// in `Trajectory::metadata`.
    #[must_use]
    pub fn with_preserve_metadata(mut self, preserve: bool) -> Self {
        self.preserve_metadata = preserve;
        self
    }
}

/// Normalizes ATIF (Agent Trajectory Interchange Format) rollouts into
/// [`Trajectory`] IR.
///
/// Supports:
/// - `session_id` -> `Trajectory::id`;
/// - `agent.tool_definitions` (or top-level `tools`/`tool_definitions`) ->
///   `Trajectory::declared_tools`;
/// - `steps[].source` mapping (`system` -> `System`, `user` -> `User`,
///   `agent`/`assistant` -> `Assistant`, `tool`/`environment`/`observation` -> `Tool`);
/// - `steps[].message` (string or multimodal content-part array) and
///   `steps[].reasoning_content` -> `Step::content` / `Step::reasoning`;
/// - `steps[].tool_calls[]` (`tool_call_id`, `function_name`, `arguments` object
///   or JSON string) -> `Step::tool_calls`;
/// - `steps[].observation.results[]` (`source_call_id`, `content`) expanded
///   immediately after the emitting step into [`Role::Tool`] steps so
///   `ToolContractValidator` and `LogBloatCleaner` work seamlessly;
/// - Preserving `extra` and unknown top-level fields in `Trajectory::metadata`
///   for fail-closed verifier stripping.
#[derive(Debug, Clone, Default)]
pub struct AtifAdapter {
    config: AtifAdapterConfig,
}

impl AtifAdapter {
    /// Creates an [`AtifAdapter`] with [`AtifAdapterConfig::new`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an [`AtifAdapter`] from an explicit [`AtifAdapterConfig`].
    #[must_use]
    pub fn from_config(config: AtifAdapterConfig) -> Self {
        Self { config }
    }

    /// Returns the active [`AtifAdapterConfig`].
    #[must_use]
    pub fn config(&self) -> &AtifAdapterConfig {
        &self.config
    }

    fn extract_id(&self, obj: &serde_json::Map<String, Value>) -> String {
        for key in ["session_id", "id", "trajectory_id", "task_id"] {
            if let Some(id) = obj
                .get(key)
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                return id.to_string();
            }
        }
        self.config.default_id.clone()
    }

    fn extract_declared_tools(obj: &serde_json::Map<String, Value>) -> Vec<String> {
        let candidates = obj
            .get("agent")
            .and_then(|agent| agent.get("tool_definitions"))
            .or_else(|| obj.get("tool_definitions"))
            .or_else(|| obj.get("tools"))
            .and_then(Value::as_array);

        let Some(tools) = candidates else {
            return Vec::new();
        };

        let mut declared = Vec::with_capacity(tools.len());
        for entry in tools {
            let name = entry
                .as_str()
                .or_else(|| entry.get("name").and_then(Value::as_str))
                .or_else(|| {
                    entry
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(Value::as_str)
                });
            if let Some(name) = name.map(str::trim).filter(|s| !s.is_empty()) {
                declared.push(name.to_string());
            }
        }
        declared
    }

    fn extract_metadata(&self, obj: &serde_json::Map<String, Value>) -> BTreeMap<String, Value> {
        let mut metadata = BTreeMap::new();
        if !self.config.preserve_metadata {
            return metadata;
        }

        if let Some(extra_obj) = obj.get("extra").and_then(Value::as_object) {
            for (k, v) in extra_obj {
                metadata.insert(k.clone(), v.clone());
            }
        }
        if let Some(meta_obj) = obj.get("metadata").and_then(Value::as_object) {
            for (k, v) in meta_obj {
                metadata.entry(k.clone()).or_insert_with(|| v.clone());
            }
        }
        for (k, v) in obj {
            if matches!(k.as_str(), "session_id" | "steps" | "extra" | "metadata") {
                continue;
            }
            metadata.entry(k.clone()).or_insert_with(|| v.clone());
        }
        metadata
    }

    fn parse_step(raw: &Value, index: usize, out: &mut Vec<Step>) -> Result<()> {
        let obj = raw.as_object().ok_or_else(|| {
            TraceError::InvalidSchema(format!("ATIF steps[{index}] must be a JSON object"))
        })?;

        let source_str = obj
            .get("source")
            .or_else(|| obj.get("role"))
            .and_then(Value::as_str)
            .ok_or_else(|| {
                TraceError::InvalidSchema(format!("ATIF steps[{index}] missing `source`"))
            })?;

        let role = match source_str.to_ascii_lowercase().as_str() {
            "system" => Role::System,
            "user" => Role::User,
            "agent" | "assistant" => Role::Assistant,
            "tool" | "environment" | "observation" => Role::Tool,
            other => {
                return Err(TraceError::InvalidSchema(format!(
                    "ATIF steps[{index}] has unsupported source `{other}`"
                )));
            }
        };

        let content =
            Self::extract_text_content(obj.get("message").or_else(|| obj.get("content")), index)?;
        let reasoning = obj
            .get("reasoning_content")
            .or_else(|| obj.get("reasoning"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string);

        let mut tool_calls = Vec::new();
        if let Some(calls) = obj.get("tool_calls").and_then(Value::as_array) {
            for (call_idx, call_val) in calls.iter().enumerate() {
                tool_calls.push(Self::parse_tool_call(call_val, index, call_idx)?);
            }
        }

        let tool_call_id = obj
            .get("source_call_id")
            .or_else(|| obj.get("tool_call_id"))
            .and_then(Value::as_str)
            .map(str::to_string);

        out.push(Step {
            role,
            content,
            reasoning,
            tool_calls,
            tool_call_id,
        });

        // Expand ATIF embedded `observation.results[]` into subsequent `Role::Tool` steps.
        if let Some(results) = obj
            .get("observation")
            .and_then(|obs| obs.get("results"))
            .and_then(Value::as_array)
        {
            for (res_idx, result_val) in results.iter().enumerate() {
                let res_obj = result_val.as_object().ok_or_else(|| {
                    TraceError::InvalidSchema(format!(
                        "ATIF steps[{index}].observation.results[{res_idx}] must be an object"
                    ))
                })?;
                let source_call_id = res_obj
                    .get("source_call_id")
                    .or_else(|| res_obj.get("tool_call_id"))
                    .and_then(Value::as_str)
                    .map(str::to_string);
                let obs_content = Self::extract_text_content(res_obj.get("content"), index)?;
                out.push(Step::tool(source_call_id, obs_content));
            }
        }

        Ok(())
    }

    fn parse_tool_call(raw: &Value, step_idx: usize, call_idx: usize) -> Result<ToolCall> {
        let obj = raw.as_object().ok_or_else(|| {
            TraceError::InvalidSchema(format!(
                "ATIF steps[{step_idx}].tool_calls[{call_idx}] must be an object"
            ))
        })?;

        let id = obj
            .get("tool_call_id")
            .or_else(|| obj.get("id"))
            .and_then(Value::as_str)
            .map(str::to_string);

        let name = obj
            .get("function_name")
            .or_else(|| obj.get("name"))
            .or_else(|| obj.get("function").and_then(|f| f.get("name")))
            .and_then(Value::as_str)
            .ok_or_else(|| {
                TraceError::InvalidSchema(format!(
                    "ATIF steps[{step_idx}].tool_calls[{call_idx}] missing `function_name`"
                ))
            })?
            .to_string();

        let arguments = match obj
            .get("arguments")
            .or_else(|| obj.get("function").and_then(|f| f.get("arguments")))
        {
            None | Some(Value::Null) => "{}".to_string(),
            Some(Value::String(s)) => s.clone(),
            Some(other) => serde_json::to_string(other)?,
        };

        Ok(ToolCall::new(id, name, arguments))
    }

    fn extract_text_content(value: Option<&Value>, step_idx: usize) -> Result<String> {
        match value {
            None | Some(Value::Null) => Ok(String::new()),
            Some(Value::String(s)) => Ok(s.clone()),
            Some(Value::Array(parts)) => {
                let text = parts
                    .iter()
                    .filter_map(|part| {
                        part.as_str()
                            .or_else(|| part.get("text").and_then(Value::as_str))
                    })
                    .collect::<Vec<_>>()
                    .join("\n");
                Ok(text)
            }
            Some(other) => Err(TraceError::InvalidSchema(format!(
                "ATIF steps[{step_idx}] has unsupported content type: {other}"
            ))),
        }
    }
}

impl TrajectoryAdapter for AtifAdapter {
    fn format_name(&self) -> &'static str {
        "atif"
    }

    fn parse_value(&self, value: &Value) -> Result<Trajectory> {
        let obj = value.as_object().ok_or_else(|| {
            TraceError::InvalidSchema("ATIF trajectory record must be a JSON object".to_string())
        })?;

        let raw_steps = obj.get("steps").and_then(Value::as_array).ok_or_else(|| {
            TraceError::InvalidSchema("ATIF trajectory missing `steps` array".to_string())
        })?;

        let mut steps = Vec::with_capacity(raw_steps.len());
        for (idx, step) in raw_steps.iter().enumerate() {
            Self::parse_step(step, idx, &mut steps)?;
        }

        Ok(Trajectory {
            id: self.extract_id(obj),
            declared_tools: Self::extract_declared_tools(obj),
            steps,
            metadata: self.extract_metadata(obj),
        })
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn parses_atif_v1_trajectory_with_embedded_observation_results() {
        let record = json!({
            "schema_version": "ATIF-v1.2",
            "session_id": "harbor-session-42",
            "agent": {
                "name": "terminus-2",
                "version": "1.0.0",
                "tool_definitions": [
                    { "name": "bash", "description": "Run shell command" }
                ]
            },
            "extra": {
                "verifier_score": 1.0
            },
            "steps": [
                { "step_id": 1, "source": "system", "message": "You are a terminal agent." },
                { "step_id": 2, "source": "user", "message": "Fix src/math.py" },
                {
                    "step_id": 3,
                    "source": "agent",
                    "message": "Running pytest.",
                    "reasoning_content": "Inspecting current test failures.",
                    "tool_calls": [
                        {
                            "tool_call_id": "call_1",
                            "function_name": "bash",
                            "arguments": { "command": "pytest -q" }
                        }
                    ],
                    "observation": {
                        "results": [
                            {
                                "source_call_id": "call_1",
                                "content": "1 failed in 0.12s"
                            }
                        ]
                    }
                }
            ]
        });

        let adapter: Box<dyn TrajectoryAdapter> = Box::new(AtifAdapter::new());
        let traj = adapter.parse_value(&record).expect("parse ATIF record");

        assert_eq!(traj.id, "harbor-session-42");
        assert_eq!(traj.declared_tools, vec!["bash"]);
        assert_eq!(traj.steps.len(), 4);
        assert_eq!(traj.steps[0].role, Role::System);
        assert_eq!(traj.steps[1].role, Role::User);
        assert_eq!(traj.steps[2].role, Role::Assistant);
        assert_eq!(
            traj.steps[2].reasoning.as_deref(),
            Some("Inspecting current test failures.")
        );
        assert_eq!(traj.steps[2].tool_calls[0].id.as_deref(), Some("call_1"));
        assert_eq!(traj.steps[2].tool_calls[0].name, "bash");
        assert!(traj.steps[2].tool_calls[0].arguments.contains("pytest -q"));
        assert_eq!(traj.steps[3].role, Role::Tool);
        assert_eq!(traj.steps[3].tool_call_id.as_deref(), Some("call_1"));
        assert_eq!(traj.steps[3].content, "1 failed in 0.12s");
        // Flattened `extra.verifier_score` preserved for fail-closed VerifierStripper.
        assert_eq!(traj.metadata.get("verifier_score"), Some(&json!(1.0)));
    }
}
