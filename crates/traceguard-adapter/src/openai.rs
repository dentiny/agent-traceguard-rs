//! Adapter normalizing OpenAI Chat Completions / fine-tuning JSONL records into
//! [`Trajectory`] IR.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use traceguard_core::{Result, Role, Step, ToolCall, TraceError, Trajectory};

use crate::adapter::TrajectoryAdapter;

/// Configuration controlling [`OpenAiAdapter`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiAdapterConfig {
    /// Fallback trajectory identifier when no `id` / `trajectory_id` / `task_id`
    /// field is present (default: `"unnamed"`).
    pub default_id: String,
    /// Copy unknown top-level JSON keys into `Trajectory::metadata` so
    /// downstream `VerifierStripper` can detect leaked keys fail-closed
    /// (default: `true`).
    pub preserve_extra_top_level_fields: bool,
}

impl Default for OpenAiAdapterConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl OpenAiAdapterConfig {
    /// Creates an [`OpenAiAdapterConfig`] with recommended defaults.
    #[must_use]
    pub fn new() -> Self {
        Self {
            default_id: "unnamed".to_string(),
            preserve_extra_top_level_fields: true,
        }
    }

    /// Sets the fallback trajectory identifier.
    #[must_use]
    pub fn with_default_id(mut self, id: impl Into<String>) -> Self {
        self.default_id = id.into();
        self
    }

    /// Controls whether extra top-level JSON fields are preserved in `metadata`.
    #[must_use]
    pub fn with_preserve_extra_top_level_fields(mut self, preserve: bool) -> Self {
        self.preserve_extra_top_level_fields = preserve;
        self
    }
}

/// Normalizes OpenAI Chat Completions / SFT JSONL trajectories into
/// [`Trajectory`] IR.
///
/// Supports:
/// - `role` mapping (`system`/`developer` -> `System`, `user` -> `User`,
///   `assistant` -> `Assistant`, `tool`/`function` -> `Tool`);
/// - String or block-array `content` (`[{"type":"text","text":"..."}]`);
/// - `reasoning_content` / `reasoning` fields and reasoning content blocks;
/// - `tool_calls` (nested `function.{name, arguments}` or flat) and legacy
///   `function_call`;
/// - `tools` schema extraction into `Trajectory::declared_tools`;
/// - Preserving top-level metadata / extra fields for fail-closed verifier
///   stripping.
#[derive(Debug, Clone, Default)]
pub struct OpenAiAdapter {
    config: OpenAiAdapterConfig,
}

impl OpenAiAdapter {
    /// Creates an [`OpenAiAdapter`] with [`OpenAiAdapterConfig::new`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an [`OpenAiAdapter`] from an explicit [`OpenAiAdapterConfig`].
    #[must_use]
    pub fn from_config(config: OpenAiAdapterConfig) -> Self {
        Self { config }
    }

    /// Returns the active [`OpenAiAdapterConfig`].
    #[must_use]
    pub fn config(&self) -> &OpenAiAdapterConfig {
        &self.config
    }

    fn extract_id(&self, obj: &serde_json::Map<String, Value>) -> String {
        for key in ["id", "trajectory_id", "task_id", "sample_id"] {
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
        let Some(tools) = obj.get("tools").and_then(Value::as_array) else {
            return Vec::new();
        };
        let mut declared = Vec::with_capacity(tools.len());
        for entry in tools {
            let name = entry
                .as_str()
                .or_else(|| {
                    entry
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(Value::as_str)
                })
                .or_else(|| entry.get("name").and_then(Value::as_str));
            if let Some(name) = name.map(str::trim).filter(|s| !s.is_empty()) {
                declared.push(name.to_string());
            }
        }
        declared
    }

    fn extract_metadata(&self, obj: &serde_json::Map<String, Value>) -> BTreeMap<String, Value> {
        let mut metadata = BTreeMap::new();
        if let Some(meta_obj) = obj.get("metadata").and_then(Value::as_object) {
            for (k, v) in meta_obj {
                metadata.insert(k.clone(), v.clone());
            }
        }
        if self.config.preserve_extra_top_level_fields {
            for (k, v) in obj {
                if matches!(k.as_str(), "id" | "messages" | "tools" | "metadata") {
                    continue;
                }
                metadata.entry(k.clone()).or_insert_with(|| v.clone());
            }
        }
        metadata
    }

    fn parse_message(raw: &Value, index: usize) -> Result<Step> {
        let obj = raw.as_object().ok_or_else(|| {
            TraceError::InvalidSchema(format!("messages[{index}] must be a JSON object"))
        })?;

        let role_str = obj.get("role").and_then(Value::as_str).ok_or_else(|| {
            TraceError::InvalidSchema(format!("messages[{index}] missing `role`"))
        })?;
        let role = match role_str.to_ascii_lowercase().as_str() {
            "system" | "developer" => Role::System,
            "user" => Role::User,
            "assistant" => Role::Assistant,
            "tool" | "function" => Role::Tool,
            other => {
                return Err(TraceError::InvalidSchema(format!(
                    "messages[{index}] has unsupported OpenAI role `{other}`"
                )));
            }
        };

        let (content, block_reasoning) = Self::extract_content(obj.get("content"))?;
        let explicit_reasoning = obj
            .get("reasoning_content")
            .or_else(|| obj.get("reasoning"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let reasoning = explicit_reasoning.or(block_reasoning);

        let mut tool_calls = Vec::new();
        if let Some(calls) = obj.get("tool_calls").and_then(Value::as_array) {
            for (call_idx, call_val) in calls.iter().enumerate() {
                tool_calls.push(Self::parse_tool_call(call_val, index, call_idx)?);
            }
        } else if let Some(fn_call) = obj.get("function_call").filter(|v| v.is_object()) {
            tool_calls.push(Self::parse_tool_call(fn_call, index, 0)?);
        }

        let tool_call_id = obj
            .get("tool_call_id")
            .or_else(|| obj.get("call_id"))
            .and_then(Value::as_str)
            .map(str::to_string);

        Ok(Step {
            role,
            content,
            reasoning,
            tool_calls,
            tool_call_id,
        })
    }

    fn extract_content(value: Option<&Value>) -> Result<(String, Option<String>)> {
        match value {
            None | Some(Value::Null) => Ok((String::new(), None)),
            Some(Value::String(text)) => Ok((text.clone(), None)),
            Some(Value::Array(blocks)) => {
                let mut text_parts = Vec::new();
                let mut reasoning_parts = Vec::new();
                for block in blocks {
                    let kind = block.get("type").and_then(Value::as_str).unwrap_or("text");
                    match kind {
                        "thinking" | "reasoning" => {
                            if let Some(t) = block
                                .get("thinking")
                                .or_else(|| block.get("text"))
                                .and_then(Value::as_str)
                            {
                                reasoning_parts.push(t);
                            }
                        }
                        _ => {
                            if let Some(t) = block.get("text").and_then(Value::as_str) {
                                text_parts.push(t);
                            }
                        }
                    }
                }
                let reasoning = (!reasoning_parts.is_empty()).then(|| reasoning_parts.join("\n"));
                Ok((text_parts.join("\n"), reasoning))
            }
            Some(other) => Err(TraceError::InvalidSchema(format!(
                "unsupported OpenAI message content type: {other}"
            ))),
        }
    }

    fn parse_tool_call(raw: &Value, msg_idx: usize, call_idx: usize) -> Result<ToolCall> {
        let obj = raw.as_object().ok_or_else(|| {
            TraceError::InvalidSchema(format!(
                "messages[{msg_idx}].tool_calls[{call_idx}] must be an object"
            ))
        })?;
        let id = obj.get("id").and_then(Value::as_str).map(str::to_string);
        let fn_obj = obj
            .get("function")
            .and_then(Value::as_object)
            .unwrap_or(obj);

        let name = fn_obj
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                TraceError::InvalidSchema(format!(
                    "messages[{msg_idx}].tool_calls[{call_idx}] missing function name"
                ))
            })?
            .to_string();

        let arguments = match fn_obj.get("arguments") {
            None | Some(Value::Null) => String::new(),
            Some(Value::String(s)) => s.clone(),
            Some(other) => serde_json::to_string(other)?,
        };

        Ok(ToolCall::new(id, name, arguments))
    }
}

impl TrajectoryAdapter for OpenAiAdapter {
    fn format_name(&self) -> &'static str {
        "openai"
    }

    fn parse_value(&self, value: &Value) -> Result<Trajectory> {
        let obj = value.as_object().ok_or_else(|| {
            TraceError::InvalidSchema("OpenAI trajectory record must be a JSON object".to_string())
        })?;

        let messages = obj
            .get("messages")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                TraceError::InvalidSchema("OpenAI trajectory missing `messages` array".to_string())
            })?;

        let mut steps = Vec::with_capacity(messages.len());
        for (idx, msg) in messages.iter().enumerate() {
            steps.push(Self::parse_message(msg, idx)?);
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
    fn parses_openai_chat_completion_rollout_with_tools_and_reasoning() {
        let record = json!({
            "id": "swe-openai-1",
            "verifier_score": 1.0,
            "tools": [
                { "type": "function", "function": { "name": "bash" } },
                { "type": "function", "function": { "name": "edit_file" } }
            ],
            "messages": [
                { "role": "developer", "content": "You are a coding agent." },
                { "role": "user", "content": [{ "type": "text", "text": "Fix src/math.py" }] },
                {
                    "role": "assistant",
                    "content": null,
                    "reasoning_content": "Let me run pytest first.",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": { "name": "bash", "arguments": "{\"command\":\"pytest -q\"}" }
                        }
                    ]
                },
                { "role": "tool", "tool_call_id": "call_1", "content": "1 passed" }
            ]
        });

        let adapter: Box<dyn TrajectoryAdapter> = Box::new(OpenAiAdapter::new());
        let traj = adapter.parse_value(&record).expect("parse openai record");

        assert_eq!(traj.id, "swe-openai-1");
        assert_eq!(traj.declared_tools, vec!["bash", "edit_file"]);
        assert_eq!(traj.steps.len(), 4);
        assert_eq!(traj.steps[0].role, Role::System);
        assert_eq!(traj.steps[1].content, "Fix src/math.py");
        assert_eq!(
            traj.steps[2].reasoning.as_deref(),
            Some("Let me run pytest first.")
        );
        assert_eq!(traj.steps[2].tool_calls[0].id.as_deref(), Some("call_1"));
        assert_eq!(traj.steps[2].tool_calls[0].name, "bash");
        assert_eq!(traj.steps[3].role, Role::Tool);
        assert_eq!(traj.steps[3].tool_call_id.as_deref(), Some("call_1"));
        // Extra top-level verifier field preserved so VerifierStripper catches it fail-closed.
        assert_eq!(traj.metadata.get("verifier_score"), Some(&json!(1.0)));
    }
}
