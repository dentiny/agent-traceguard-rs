//! Adapter normalizing Anthropic Messages API JSONL records (`system`,
//! `thinking`, `tool_use`, and `tool_result` blocks) into [`Trajectory`] IR.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use traceguard_core::{Result, Role, Step, ToolCall, TraceError, Trajectory};

use crate::adapter::TrajectoryAdapter;

/// Configuration controlling [`AnthropicAdapter`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnthropicAdapterConfig {
    /// Fallback trajectory identifier when no `id` / `trajectory_id` / `task_id`
    /// field is present (default: `"unnamed"`).
    pub default_id: String,
    /// Copy unknown top-level JSON keys into `Trajectory::metadata` so
    /// downstream `VerifierStripper` can detect leaked keys fail-closed
    /// (default: `true`).
    pub preserve_extra_top_level_fields: bool,
}

impl Default for AnthropicAdapterConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl AnthropicAdapterConfig {
    /// Creates an [`AnthropicAdapterConfig`] with recommended defaults.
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

/// Normalizes Anthropic Messages API rollouts into [`Trajectory`] IR.
///
/// Supports:
/// - Top-level `system` prompt (plain string or text-block array) -> [`Role::System`];
/// - Top-level `tools` schema -> `Trajectory::declared_tools`;
/// - `assistant` block arrays with `text`, `thinking`, and `tool_use` blocks
///   (serializing `input` JSON objects into `ToolCall::arguments`);
/// - `user` messages containing `tool_result` blocks cleanly split into
///   [`Role::Tool`] steps linked via `tool_use_id` (preserving any accompanying
///   `text` blocks as a [`Role::User`] step);
/// - Preserving extra top-level keys in `Trajectory::metadata` for fail-closed
///   verifier stripping.
#[derive(Debug, Clone, Default)]
pub struct AnthropicAdapter {
    config: AnthropicAdapterConfig,
}

impl AnthropicAdapter {
    /// Creates an [`AnthropicAdapter`] with [`AnthropicAdapterConfig::new`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an [`AnthropicAdapter`] from an explicit [`AnthropicAdapterConfig`].
    #[must_use]
    pub fn from_config(config: AnthropicAdapterConfig) -> Self {
        Self { config }
    }

    /// Returns the active [`AnthropicAdapterConfig`].
    #[must_use]
    pub fn config(&self) -> &AnthropicAdapterConfig {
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
                .or_else(|| entry.get("name").and_then(Value::as_str));
            if let Some(name) = name.map(str::trim).filter(|s| !s.is_empty()) {
                declared.push(name.to_string());
            }
        }
        declared
    }

    fn extract_system_step(obj: &serde_json::Map<String, Value>) -> Result<Option<Step>> {
        let Some(sys) = obj.get("system") else {
            return Ok(None);
        };
        match sys {
            Value::Null => Ok(None),
            Value::String(text) => Ok((!text.is_empty()).then(|| Step::system(text.clone()))),
            Value::Array(blocks) => {
                let text = Self::join_text_blocks(blocks);
                Ok((!text.is_empty()).then(|| Step::system(text)))
            }
            other => Err(TraceError::InvalidSchema(format!(
                "unsupported Anthropic `system` field type: {other}"
            ))),
        }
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
                if matches!(
                    k.as_str(),
                    "id" | "system" | "messages" | "tools" | "metadata"
                ) {
                    continue;
                }
                metadata.entry(k.clone()).or_insert_with(|| v.clone());
            }
        }
        metadata
    }

    fn parse_message(raw: &Value, index: usize, out: &mut Vec<Step>) -> Result<()> {
        let obj = raw.as_object().ok_or_else(|| {
            TraceError::InvalidSchema(format!("messages[{index}] must be a JSON object"))
        })?;

        let role_str = obj.get("role").and_then(Value::as_str).ok_or_else(|| {
            TraceError::InvalidSchema(format!("messages[{index}] missing `role`"))
        })?;

        match role_str.to_ascii_lowercase().as_str() {
            "assistant" => {
                out.push(Self::parse_assistant_message(obj, index)?);
                Ok(())
            }
            "user" => Self::parse_user_message(obj, index, out),
            "system" => {
                let content = Self::extract_plain_or_block_text(obj.get("content"), index)?;
                out.push(Step::system(content));
                Ok(())
            }
            other => Err(TraceError::InvalidSchema(format!(
                "messages[{index}] has unsupported Anthropic role `{other}`"
            ))),
        }
    }

    fn parse_assistant_message(
        obj: &serde_json::Map<String, Value>,
        msg_idx: usize,
    ) -> Result<Step> {
        match obj.get("content") {
            None | Some(Value::Null) => Ok(Step::assistant(String::new())),
            Some(Value::String(text)) => Ok(Step::assistant(text.clone())),
            Some(Value::Array(blocks)) => {
                let mut text_parts = Vec::new();
                let mut thinking_parts = Vec::new();
                let mut tool_calls = Vec::new();

                for (block_idx, block) in blocks.iter().enumerate() {
                    let kind = block.get("type").and_then(Value::as_str).unwrap_or("text");
                    match kind {
                        "text" => {
                            if let Some(t) = block.get("text").and_then(Value::as_str) {
                                text_parts.push(t);
                            }
                        }
                        "thinking" => {
                            if let Some(t) = block
                                .get("thinking")
                                .or_else(|| block.get("text"))
                                .and_then(Value::as_str)
                            {
                                thinking_parts.push(t);
                            }
                        }
                        "tool_use" => {
                            tool_calls.push(Self::parse_tool_use(block, msg_idx, block_idx)?);
                        }
                        _ => {}
                    }
                }

                let reasoning = (!thinking_parts.is_empty()).then(|| thinking_parts.join("\n"));
                Ok(Step {
                    role: Role::Assistant,
                    content: text_parts.join("\n"),
                    reasoning,
                    tool_calls,
                    tool_call_id: None,
                })
            }
            Some(other) => Err(TraceError::InvalidSchema(format!(
                "messages[{msg_idx}] has unsupported assistant content type: {other}"
            ))),
        }
    }

    fn parse_user_message(
        obj: &serde_json::Map<String, Value>,
        msg_idx: usize,
        out: &mut Vec<Step>,
    ) -> Result<()> {
        match obj.get("content") {
            None | Some(Value::Null) => {
                out.push(Step::user(String::new()));
                Ok(())
            }
            Some(Value::String(text)) => {
                out.push(Step::user(text.clone()));
                Ok(())
            }
            Some(Value::Array(blocks)) => {
                let mut user_text = Vec::new();
                let mut emitted_tool_result = false;

                for (block_idx, block) in blocks.iter().enumerate() {
                    let kind = block.get("type").and_then(Value::as_str).unwrap_or("text");
                    match kind {
                        "tool_result" => {
                            let tool_use_id = block
                                .get("tool_use_id")
                                .and_then(Value::as_str)
                                .map(str::to_string);
                            let content =
                                Self::extract_plain_or_block_text(block.get("content"), block_idx)?;
                            out.push(Step::tool(tool_use_id, content));
                            emitted_tool_result = true;
                        }
                        "text" => {
                            if let Some(t) = block.get("text").and_then(Value::as_str) {
                                user_text.push(t);
                            }
                        }
                        _ => {}
                    }
                }

                if !user_text.is_empty() || !emitted_tool_result {
                    out.push(Step::user(user_text.join("\n")));
                }
                Ok(())
            }
            Some(other) => Err(TraceError::InvalidSchema(format!(
                "messages[{msg_idx}] has unsupported user content type: {other}"
            ))),
        }
    }

    fn parse_tool_use(block: &Value, msg_idx: usize, block_idx: usize) -> Result<ToolCall> {
        let id = block.get("id").and_then(Value::as_str).map(str::to_string);
        let name = block
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                TraceError::InvalidSchema(format!(
                    "messages[{msg_idx}].content[{block_idx}] tool_use missing `name`"
                ))
            })?
            .to_string();

        let arguments = match block.get("input") {
            None | Some(Value::Null) => "{}".to_string(),
            Some(Value::String(s)) => s.clone(),
            Some(other) => serde_json::to_string(other)?,
        };

        Ok(ToolCall::new(id, name, arguments))
    }

    fn extract_plain_or_block_text(value: Option<&Value>, idx: usize) -> Result<String> {
        match value {
            None | Some(Value::Null) => Ok(String::new()),
            Some(Value::String(s)) => Ok(s.clone()),
            Some(Value::Array(blocks)) => Ok(Self::join_text_blocks(blocks)),
            Some(other) => Err(TraceError::InvalidSchema(format!(
                "block[{idx}] has unsupported content type: {other}"
            ))),
        }
    }

    fn join_text_blocks(blocks: &[Value]) -> String {
        blocks
            .iter()
            .filter_map(|block| block.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n")
    }
}

impl TrajectoryAdapter for AnthropicAdapter {
    fn format_name(&self) -> &'static str {
        "anthropic"
    }

    fn parse_value(&self, value: &Value) -> Result<Trajectory> {
        let obj = value.as_object().ok_or_else(|| {
            TraceError::InvalidSchema(
                "Anthropic trajectory record must be a JSON object".to_string(),
            )
        })?;

        let messages = obj
            .get("messages")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                TraceError::InvalidSchema(
                    "Anthropic trajectory missing `messages` array".to_string(),
                )
            })?;

        let mut steps = Vec::with_capacity(messages.len() + 1);
        if let Some(sys_step) = Self::extract_system_step(obj)? {
            steps.push(sys_step);
        }
        for (idx, msg) in messages.iter().enumerate() {
            Self::parse_message(msg, idx, &mut steps)?;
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
    fn parses_anthropic_messages_with_system_thinking_tool_use_and_tool_result() {
        let record = json!({
            "id": "swe-claude-1",
            "gold_patch": "diff --git ...",
            "system": [{ "type": "text", "text": "You are a coding agent." }],
            "tools": [
                { "name": "bash", "input_schema": { "type": "object" } }
            ],
            "messages": [
                { "role": "user", "content": "Fix src/math.py" },
                {
                    "role": "assistant",
                    "content": [
                        { "type": "thinking", "thinking": "Let me run pytest." },
                        { "type": "text", "text": "Running tests now." },
                        {
                            "type": "tool_use",
                            "id": "toolu_01",
                            "name": "bash",
                            "input": { "command": "pytest -q" }
                        }
                    ]
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_01",
                            "content": [{ "type": "text", "text": "1 passed" }]
                        }
                    ]
                }
            ]
        });

        let adapter: Box<dyn TrajectoryAdapter> = Box::new(AnthropicAdapter::new());
        let traj = adapter
            .parse_value(&record)
            .expect("parse anthropic record");

        assert_eq!(traj.id, "swe-claude-1");
        assert_eq!(traj.declared_tools, vec!["bash"]);
        assert_eq!(traj.steps.len(), 4);
        assert_eq!(traj.steps[0].role, Role::System);
        assert_eq!(traj.steps[1].role, Role::User);
        assert_eq!(traj.steps[2].role, Role::Assistant);
        assert_eq!(traj.steps[2].content, "Running tests now.");
        assert_eq!(
            traj.steps[2].reasoning.as_deref(),
            Some("Let me run pytest.")
        );
        assert_eq!(traj.steps[2].tool_calls[0].id.as_deref(), Some("toolu_01"));
        assert_eq!(traj.steps[2].tool_calls[0].name, "bash");
        assert!(traj.steps[2].tool_calls[0].arguments.contains("pytest -q"));
        assert_eq!(traj.steps[3].role, Role::Tool);
        assert_eq!(traj.steps[3].tool_call_id.as_deref(), Some("toolu_01"));
        assert_eq!(traj.steps[3].content, "1 passed");
        // Extra top-level gold_patch preserved for fail-closed VerifierStripper.
        assert!(traj.metadata.contains_key("gold_patch"));
    }
}
