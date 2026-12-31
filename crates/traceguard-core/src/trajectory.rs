//! Universal multi-turn agent trajectory intermediate representation (IR).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::Result;

/// Speaker role for a single trajectory step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    /// System prompt / harness instructions (must never receive loss supervision).
    System,
    /// User prompt or task specification (must never receive loss supervision).
    User,
    /// Model response, reasoning trace, and emitted tool calls.
    Assistant,
    /// Environment / tool execution output (must never receive loss supervision).
    Tool,
}

impl Role {
    /// Encodes the role into a compact byte code for token-level role masks.
    ///
    /// - `0`: [`Role::System`]
    /// - `1`: [`Role::User`]
    /// - `2`: [`Role::Assistant`]
    /// - `3`: [`Role::Tool`]
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::System => 0,
            Self::User => 1,
            Self::Assistant => 2,
            Self::Tool => 3,
        }
    }

    /// Decodes a compact byte code back into a [`Role`].
    #[must_use]
    pub const fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::System),
            1 => Some(Self::User),
            2 => Some(Self::Assistant),
            3 => Some(Self::Tool),
            _ => None,
        }
    }

    /// Returns `true` if tokens belonging to this role are allowed to carry
    /// `loss_mask = 1` during SFT / RFT training.
    #[must_use]
    pub const fn is_supervised_allowed(self) -> bool {
        matches!(self, Self::Assistant)
    }
}

/// A single structured tool invocation emitted by an [`Role::Assistant`] step.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    /// Optional call identifier paired with a subsequent [`Role::Tool`] step's
    /// `tool_call_id`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// Tool function name (must match an entry in `Trajectory::declared_tools`).
    pub name: String,
    /// Raw JSON-encoded arguments string supplied to the tool.
    #[serde(default)]
    pub arguments: String,
}

impl ToolCall {
    /// Creates a new [`ToolCall`].
    #[must_use]
    pub fn new(id: Option<String>, name: impl Into<String>, arguments: impl Into<String>) -> Self {
        Self {
            id,
            name: name.into(),
            arguments: arguments.into(),
        }
    }

    /// Parses [`Self::arguments`] as JSON.
    pub fn parsed_arguments(&self) -> Result<Value> {
        Ok(serde_json::from_str(&self.arguments)?)
    }
}

/// One turn in an agent rollout trajectory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Step {
    /// Speaker role for this turn.
    pub role: Role,
    /// Primary text payload (prompt, assistant reply, or tool output).
    #[serde(default)]
    pub content: String,
    /// Optional chain-of-thought / reasoning trace emitted by the assistant.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
    /// Tool invocations emitted in this step (typically non-empty only for
    /// [`Role::Assistant`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    /// Identifier linking a [`Role::Tool`] response back to its originating
    /// [`ToolCall::id`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl Step {
    /// Constructs a [`Role::System`] step.
    #[must_use]
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: Role::System,
            content: content.into(),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    /// Constructs a [`Role::User`] step.
    #[must_use]
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: content.into(),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    /// Constructs a [`Role::Assistant`] step.
    #[must_use]
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: Role::Assistant,
            content: content.into(),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    /// Constructs a [`Role::Tool`] step linked to `tool_call_id`.
    #[must_use]
    pub fn tool(tool_call_id: Option<String>, content: impl Into<String>) -> Self {
        Self {
            role: Role::Tool,
            content: content.into(),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id,
        }
    }

    /// Attaches a reasoning trace to this step.
    #[must_use]
    pub fn with_reasoning(mut self, reasoning: impl Into<String>) -> Self {
        self.reasoning = Some(reasoning.into());
        self
    }

    /// Attaches tool calls to this step.
    #[must_use]
    pub fn with_tool_calls(mut self, tool_calls: Vec<ToolCall>) -> Self {
        self.tool_calls = tool_calls;
        self
    }
}

/// Quantitative summary metrics collected for a single [`Trajectory`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrajectoryMetrics {
    /// Total number of turns in the trajectory.
    pub num_steps: usize,
    /// Number of [`Role::Assistant`] turns.
    pub num_assistant_steps: usize,
    /// Number of [`Role::Tool`] turns.
    pub num_tool_steps: usize,
    /// Total number of tool calls across all turns.
    pub num_tool_calls: usize,
    /// Total character count across content, reasoning, and tool call arguments.
    pub total_chars: usize,
    /// Total character count across [`Role::Tool`] outputs.
    pub tool_output_chars: usize,
    /// Number of verifier/grader/oracle metadata fields stripped.
    pub stripped_verifier_fields: usize,
}

/// Normalized multi-turn agent trajectory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Trajectory {
    /// Unique trajectory identifier (e.g., task or rollout ID).
    pub id: String,
    /// Whitelist of tool names declared in the environment schema.
    #[serde(default)]
    pub declared_tools: Vec<String>,
    /// Ordered sequence of conversation / execution turns.
    #[serde(default)]
    pub steps: Vec<Step>,
    /// Arbitrary trajectory-level metadata stored in deterministic key order.
    #[serde(default)]
    pub metadata: BTreeMap<String, Value>,
}

impl Trajectory {
    /// Creates an empty [`Trajectory`] with the given identifier.
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            declared_tools: Vec::new(),
            steps: Vec::new(),
            metadata: BTreeMap::new(),
        }
    }

    /// Computes summary structural metrics for this trajectory.
    #[must_use]
    pub fn metrics(&self) -> TrajectoryMetrics {
        let mut metrics = TrajectoryMetrics {
            num_steps: self.steps.len(),
            ..TrajectoryMetrics::default()
        };

        for step in &self.steps {
            let content_len = step.content.chars().count();
            let reasoning_len = step
                .reasoning
                .as_deref()
                .map_or(0, |text| text.chars().count());
            let args_len: usize = step
                .tool_calls
                .iter()
                .map(|call| call.arguments.chars().count())
                .sum();

            metrics.total_chars += content_len + reasoning_len + args_len;
            metrics.num_tool_calls += step.tool_calls.len();

            match step.role {
                Role::Assistant => metrics.num_assistant_steps += 1,
                Role::Tool => {
                    metrics.num_tool_steps += 1;
                    metrics.tool_output_chars += content_len;
                }
                Role::System | Role::User => {}
            }
        }

        metrics
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn role_byte_encoding_roundtrip() {
        for role in [Role::System, Role::User, Role::Assistant, Role::Tool] {
            let code = role.as_u8();
            assert_eq!(Role::from_u8(code), Some(role));
        }
        assert_eq!(Role::from_u8(4), None);
        assert!(Role::Assistant.is_supervised_allowed());
        assert!(!Role::System.is_supervised_allowed());
        assert!(!Role::User.is_supervised_allowed());
        assert!(!Role::Tool.is_supervised_allowed());
    }

    #[test]
    fn trajectory_serde_roundtrip_and_metrics() {
        let mut traj = Trajectory::new("rollout-001");
        traj.declared_tools = vec!["bash".to_string(), "edit_file".to_string()];
        traj.steps = vec![
            Step::system("You are a coding agent."),
            Step::user("Fix the bug in src/math.py."),
            Step::assistant("Running tests first.")
                .with_reasoning("Let me inspect the failure.")
                .with_tool_calls(vec![ToolCall::new(
                    Some("call_1".to_string()),
                    "bash",
                    r#"{"cmd":"pytest -q"}"#,
                )]),
            Step::tool(Some("call_1".to_string()), "1 failed in 0.12s"),
        ];
        traj.metadata
            .insert("repo".to_string(), Value::String("demo/math".to_string()));

        let json = serde_json::to_string(&traj).expect("serialize trajectory");
        let decoded: Trajectory = serde_json::from_str(&json).expect("deserialize trajectory");
        assert_eq!(decoded, traj);

        let parsed = decoded.steps[2].tool_calls[0]
            .parsed_arguments()
            .expect("valid json arguments");
        assert_eq!(parsed["cmd"], "pytest -q");

        let metrics = decoded.metrics();
        assert_eq!(metrics.num_steps, 4);
        assert_eq!(metrics.num_assistant_steps, 1);
        assert_eq!(metrics.num_tool_steps, 1);
        assert_eq!(metrics.num_tool_calls, 1);
        assert_eq!(
            metrics.tool_output_chars,
            "1 failed in 0.12s".chars().count()
        );
    }
}
