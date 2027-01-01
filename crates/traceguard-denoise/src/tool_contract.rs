//! Structural contract validation for agent tool calls and tool responses:
//! JSON argument validity, `declared_tools` whitelisting, and strict
//! `tool_call_id` pairing.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use traceguard_core::{
    AuditFinding, AuditReport, AuditRule, Result, Role, Severity, Step, ToolCall, Trajectory,
    TrajectoryTransform,
};

/// Serializable configuration controlling [`ToolContractValidator`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolContractConfig {
    /// Require parsed `ToolCall::arguments` to be a JSON object (`{...}`)
    /// rather than a bare primitive or array (default: `true`).
    pub require_json_object_args: bool,
    /// Allow empty `ToolCall::arguments` strings for zero-argument tools
    /// (default: `false`).
    pub allow_empty_args: bool,
    /// Enforce that every `ToolCall::name` appears in `Trajectory::declared_tools`
    /// whenever `declared_tools` is non-empty (default: `true`).
    pub enforce_declared_tools: bool,
    /// Fail if a trajectory invokes tools while `Trajectory::declared_tools` is
    /// empty (default: `false`).
    pub require_declared_tools_non_empty: bool,
    /// Enforce strict `tool_call_id` pairing between `Assistant` tool calls and
    /// subsequent `Role::Tool` responses (default: `true`).
    pub enforce_tool_call_pairing: bool,
    /// Severity emitted for contract violations (default: [`Severity::Critical`]).
    pub severity: Severity,
}

impl Default for ToolContractConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl ToolContractConfig {
    /// Creates a [`ToolContractConfig`] with recommended strict defaults.
    #[must_use]
    pub fn new() -> Self {
        Self {
            require_json_object_args: true,
            allow_empty_args: false,
            enforce_declared_tools: true,
            require_declared_tools_non_empty: false,
            enforce_tool_call_pairing: true,
            severity: Severity::Critical,
        }
    }

    /// Sets whether `ToolCall::arguments` must decode to a JSON object.
    #[must_use]
    pub fn with_require_json_object_args(mut self, required: bool) -> Self {
        self.require_json_object_args = required;
        self
    }

    /// Sets whether empty argument strings are allowed.
    #[must_use]
    pub fn with_allow_empty_args(mut self, allowed: bool) -> Self {
        self.allow_empty_args = allowed;
        self
    }

    /// Sets whether `declared_tools` whitelist enforcement is enabled.
    #[must_use]
    pub fn with_enforce_declared_tools(mut self, enforced: bool) -> Self {
        self.enforce_declared_tools = enforced;
        self
    }

    /// Sets whether invoking tools with an empty `declared_tools` list is rejected.
    #[must_use]
    pub fn with_require_declared_tools_non_empty(mut self, required: bool) -> Self {
        self.require_declared_tools_non_empty = required;
        self
    }

    /// Sets whether strict `tool_call_id` pairing is enforced.
    #[must_use]
    pub fn with_enforce_tool_call_pairing(mut self, enforced: bool) -> Self {
        self.enforce_tool_call_pairing = enforced;
        self
    }

    /// Sets the [`Severity`] emitted for contract violations.
    #[must_use]
    pub fn with_severity(mut self, severity: Severity) -> Self {
        self.severity = severity;
        self
    }
}

/// Validates structural tool-call contracts across a [`Trajectory`]:
///
/// 1. Only [`Role::Assistant`] steps may emit `tool_calls`.
/// 2. Every [`ToolCall::arguments`] string must be valid JSON (and a JSON
///    object by default).
/// 3. Every [`ToolCall::name`] must be non-empty and listed in
///    `Trajectory::declared_tools`.
/// 4. Every [`Role::Tool`] step's `tool_call_id` must match an outstanding
///    prior [`ToolCall::id`], with no orphan, duplicate, or unfulfilled calls.
#[derive(Debug, Clone, Default)]
pub struct ToolContractValidator {
    config: ToolContractConfig,
}

impl ToolContractValidator {
    /// Creates a [`ToolContractValidator`] with [`ToolContractConfig::new`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a [`ToolContractValidator`] from an explicit [`ToolContractConfig`].
    #[must_use]
    pub fn from_config(config: ToolContractConfig) -> Self {
        Self { config }
    }

    /// Returns the active [`ToolContractConfig`].
    #[must_use]
    pub fn config(&self) -> &ToolContractConfig {
        &self.config
    }

    fn make_finding(&self, message: String, step_idx: usize, evidence: String) -> AuditFinding {
        let finding = match self.config.severity {
            Severity::Critical => AuditFinding::critical(self.rule_id(), message),
            Severity::Warning => AuditFinding::warning(self.rule_id(), message),
        };
        finding.with_step(step_idx).with_evidence(evidence)
    }

    fn validate_tool_call(
        &self,
        call: &ToolCall,
        step_idx: usize,
        declared: &BTreeSet<&str>,
        pending_ids: &mut BTreeMap<String, usize>,
        seen_ids: &mut BTreeSet<String>,
        findings: &mut Vec<AuditFinding>,
    ) {
        let tool_name = call.name.trim();
        if tool_name.is_empty() {
            findings.push(self.make_finding(
                "tool call has empty function name".to_string(),
                step_idx,
                call.arguments.clone(),
            ));
        } else if self.config.enforce_declared_tools {
            if declared.is_empty() {
                if self.config.require_declared_tools_non_empty {
                    findings.push(self.make_finding(
                        format!("tool `{tool_name}` invoked but trajectory has no declared_tools"),
                        step_idx,
                        tool_name.to_string(),
                    ));
                }
            } else if !declared.contains(tool_name) {
                findings.push(self.make_finding(
                    format!("undeclared tool `{tool_name}` is not in declared_tools"),
                    step_idx,
                    tool_name.to_string(),
                ));
            }
        }

        let trimmed_args = call.arguments.trim();
        if trimmed_args.is_empty() {
            if !self.config.allow_empty_args {
                findings.push(self.make_finding(
                    format!("tool `{tool_name}` has empty arguments (expected valid JSON)"),
                    step_idx,
                    tool_name.to_string(),
                ));
            }
        } else {
            match call.parsed_arguments() {
                Ok(value) => {
                    if self.config.require_json_object_args && !value.is_object() {
                        findings.push(self.make_finding(
                            format!("tool `{tool_name}` arguments must be a JSON object"),
                            step_idx,
                            call.arguments.clone(),
                        ));
                    }
                }
                Err(err) => {
                    findings.push(self.make_finding(
                        format!("tool `{tool_name}` has malformed JSON arguments: {err}"),
                        step_idx,
                        call.arguments.clone(),
                    ));
                }
            }
        }

        if self.config.enforce_tool_call_pairing {
            if let Some(id) = call.id.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                if !seen_ids.insert(id.to_string()) {
                    findings.push(self.make_finding(
                        format!("duplicate tool_call id `{id}` in trajectory"),
                        step_idx,
                        id.to_string(),
                    ));
                }
                pending_ids.insert(id.to_string(), step_idx);
            }
        }
    }

    fn validate_tool_response(
        &self,
        step: &Step,
        step_idx: usize,
        pending_ids: &mut BTreeMap<String, usize>,
        findings: &mut Vec<AuditFinding>,
    ) {
        if !self.config.enforce_tool_call_pairing {
            return;
        }
        match step
            .tool_call_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(id) => {
                if pending_ids.remove(id).is_none() {
                    findings.push(self.make_finding(
                        format!(
                            "orphan or out-of-order tool response for unmatched tool_call_id `{id}`"
                        ),
                        step_idx,
                        id.to_string(),
                    ));
                }
            }
            None => {
                findings.push(self.make_finding(
                    "tool response step is missing tool_call_id".to_string(),
                    step_idx,
                    step.content.chars().take(80).collect(),
                ));
            }
        }
    }

    fn flush_unmatched_calls(
        &self,
        pending_ids: &mut BTreeMap<String, usize>,
        context: &str,
        findings: &mut Vec<AuditFinding>,
    ) {
        if !self.config.enforce_tool_call_pairing {
            return;
        }
        let remaining = std::mem::take(pending_ids);
        for (id, emitting_step) in remaining {
            findings.push(self.make_finding(
                format!("tool_call_id `{id}` had no matching tool response {context}"),
                emitting_step,
                id,
            ));
        }
    }
}

impl AuditRule for ToolContractValidator {
    fn rule_id(&self) -> &'static str {
        "denoise.tool_contract"
    }

    fn description(&self) -> &'static str {
        "Validates tool-call JSON arguments, declared_tools whitelist, and tool_call_id pairing."
    }

    fn evaluate(&self, trajectory: &Trajectory) -> Vec<AuditFinding> {
        let mut findings = Vec::new();
        let declared: BTreeSet<&str> = trajectory
            .declared_tools
            .iter()
            .map(|name| name.trim())
            .filter(|name| !name.is_empty())
            .collect();

        let mut pending_ids: BTreeMap<String, usize> = BTreeMap::new();
        let mut seen_ids: BTreeSet<String> = BTreeSet::new();

        for (step_idx, step) in trajectory.steps.iter().enumerate() {
            match step.role {
                Role::Assistant => {
                    if !pending_ids.is_empty() {
                        self.flush_unmatched_calls(
                            &mut pending_ids,
                            "before next assistant turn",
                            &mut findings,
                        );
                    }
                    for call in &step.tool_calls {
                        self.validate_tool_call(
                            call,
                            step_idx,
                            &declared,
                            &mut pending_ids,
                            &mut seen_ids,
                            &mut findings,
                        );
                    }
                }
                Role::Tool => {
                    if !step.tool_calls.is_empty() {
                        findings.push(self.make_finding(
                            "non-assistant step unexpectedly contains tool_calls".to_string(),
                            step_idx,
                            "role=tool".to_string(),
                        ));
                    }
                    self.validate_tool_response(step, step_idx, &mut pending_ids, &mut findings);
                }
                Role::System | Role::User => {
                    if !step.tool_calls.is_empty() {
                        findings.push(self.make_finding(
                            "non-assistant step unexpectedly contains tool_calls".to_string(),
                            step_idx,
                            format!("role={:?}", step.role),
                        ));
                    }
                }
            }
        }

        if !pending_ids.is_empty() {
            self.flush_unmatched_calls(&mut pending_ids, "before end of trajectory", &mut findings);
        }

        findings
    }
}

impl TrajectoryTransform for ToolContractValidator {
    fn transform_id(&self) -> &'static str {
        self.rule_id()
    }

    fn description(&self) -> &'static str {
        AuditRule::description(self)
    }

    fn apply(&self, trajectory: &mut Trajectory, report: &mut AuditReport) -> Result<()> {
        report.add_findings(self.evaluate(trajectory));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_valid_parallel_tool_calls_and_responses() {
        let mut traj = Trajectory::new("valid-tools");
        traj.declared_tools = vec!["bash".to_string(), "read_file".to_string()];
        traj.steps = vec![
            Step::user("Inspect the repo."),
            Step::assistant("Running two tools.").with_tool_calls(vec![
                ToolCall::new(Some("c1".to_string()), "bash", r#"{"command":"ls"}"#),
                ToolCall::new(
                    Some("c2".to_string()),
                    "read_file",
                    r#"{"file_path":"src/lib.rs"}"#,
                ),
            ]),
            Step::tool(Some("c1".to_string()), "src/ Cargo.toml"),
            Step::tool(Some("c2".to_string()), "pub mod core;"),
            Step::assistant("Looks good."),
        ];

        assert!(ToolContractValidator::new().evaluate(&traj).is_empty());
    }

    #[test]
    fn flags_bad_json_undeclared_tool_and_orphan_or_missing_ids() {
        let mut traj = Trajectory::new("broken-tools");
        traj.declared_tools = vec!["bash".to_string()];
        traj.steps = vec![
            Step::assistant("calling broken tools").with_tool_calls(vec![
                ToolCall::new(Some("c1".to_string()), "bash", r#"{"command":"ls""#),
                ToolCall::new(Some("c2".to_string()), "ghost_tool", r#"{"x":1}"#),
            ]),
            Step::tool(Some("c999".to_string()), "orphan result"),
            Step::assistant("continuing without resolving c1/c2"),
        ];

        let findings = ToolContractValidator::new().evaluate(&traj);
        // 1 bad JSON (c1) + 1 undeclared tool (c2) + 1 orphan (c999) + 2 unresolved (c1, c2)
        assert_eq!(findings.len(), 5);
    }
}
