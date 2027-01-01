//! Credential-leakage scanning and optional redaction (API keys, private keys,
//! and bearer tokens) with `credential_flagged` metadata tagging.

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use traceguard_core::{
    AuditFinding, AuditReport, AuditRule, Result, Severity, TraceError, Trajectory,
    TrajectoryTransform,
};

/// Metadata key set to `true` when [`CredentialGuard`] detects leaked secrets.
pub const CREDENTIAL_FLAGGED_KEY: &str = "credential_flagged";

/// Action taken by [`CredentialGuard`] when a credential is detected during
/// [`TrajectoryTransform::apply`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CredentialAction {
    /// Record findings and tag `metadata["credential_flagged"] = true` without
    /// altering text (default).
    #[default]
    FlagOnly,
    /// Replace matched secrets in place with `[REDACTED:<kind>]` in addition to
    /// recording findings and tagging `metadata["credential_flagged"] = true`.
    Redact,
}

/// Named regular expression detecting one class of leaked credential.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CredentialPattern {
    /// Short credential class label (for example, `"openai_api_key"` or `"private_key"`).
    pub kind: String,
    /// RE2-compatible regular expression matching the credential.
    pub regex: String,
}

impl CredentialPattern {
    /// Creates a new [`CredentialPattern`].
    #[must_use]
    pub fn new(kind: impl Into<String>, regex: impl Into<String>) -> Self {
        Self {
            kind: kind.into(),
            regex: regex.into(),
        }
    }
}

/// Serializable catalog of credential-detection regex patterns.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CredentialCatalog {
    /// Ordered credential patterns evaluated against trajectory text.
    #[serde(default)]
    pub patterns: Vec<CredentialPattern>,
}

impl Default for CredentialCatalog {
    fn default() -> Self {
        Self::new()
    }
}

impl CredentialCatalog {
    /// Creates a [`CredentialCatalog`] with default high-precision patterns for
    /// private keys, LLM/cloud/GitHub/Slack API keys, and bearer tokens.
    #[must_use]
    pub fn new() -> Self {
        Self {
            patterns: vec![
                CredentialPattern::new(
                    "private_key",
                    r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----",
                ),
                CredentialPattern::new("anthropic_api_key", r"\bsk-ant-[A-Za-z0-9_-]{20,}"),
                CredentialPattern::new(
                    "openai_api_key",
                    r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{20,}",
                ),
                CredentialPattern::new("aws_access_key", r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
                CredentialPattern::new(
                    "github_token",
                    r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b",
                ),
                CredentialPattern::new(
                    "github_fine_grained_pat",
                    r"\bgithub_pat_[A-Za-z0-9_]{20,}\b",
                ),
                CredentialPattern::new("slack_token", r"\bxox[baprs]-[A-Za-z0-9-]{10,}"),
                CredentialPattern::new("bearer_token", r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{20,}"),
            ],
        }
    }

    /// Creates an empty [`CredentialCatalog`] for custom-only secret rules.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            patterns: Vec::new(),
        }
    }

    /// Appends a [`CredentialPattern`] to the catalog.
    #[must_use]
    pub fn with_pattern(mut self, pattern: CredentialPattern) -> Self {
        self.patterns.push(pattern);
        self
    }
}

/// Serializable configuration controlling [`CredentialGuard`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CredentialGuardConfig {
    /// Catalog of credential patterns to scan for.
    pub catalog: CredentialCatalog,
    /// Action taken on detected credentials during [`TrajectoryTransform::apply`].
    pub action: CredentialAction,
    /// Severity emitted for credential-leak findings (default: [`Severity::Critical`]).
    pub severity: Severity,
    /// Whether to write `metadata["credential_flagged"] = true` on hit
    /// (default: `true`).
    pub set_metadata_flag: bool,
}

impl Default for CredentialGuardConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl CredentialGuardConfig {
    /// Creates a [`CredentialGuardConfig`] with default patterns,
    /// [`CredentialAction::FlagOnly`], and [`Severity::Critical`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            catalog: CredentialCatalog::new(),
            action: CredentialAction::FlagOnly,
            severity: Severity::Critical,
            set_metadata_flag: true,
        }
    }

    /// Replaces the [`CredentialCatalog`].
    #[must_use]
    pub fn with_catalog(mut self, catalog: CredentialCatalog) -> Self {
        self.catalog = catalog;
        self
    }

    /// Appends a custom [`CredentialPattern`].
    #[must_use]
    pub fn with_pattern(mut self, pattern: CredentialPattern) -> Self {
        self.catalog = self.catalog.with_pattern(pattern);
        self
    }

    /// Sets the [`CredentialAction`] performed during [`TrajectoryTransform::apply`].
    #[must_use]
    pub fn with_action(mut self, action: CredentialAction) -> Self {
        self.action = action;
        self
    }

    /// Sets the [`Severity`] emitted for credential-leak findings.
    #[must_use]
    pub fn with_severity(mut self, severity: Severity) -> Self {
        self.severity = severity;
        self
    }

    /// Controls whether `metadata["credential_flagged"]` is written on detection.
    #[must_use]
    pub fn with_set_metadata_flag(mut self, enabled: bool) -> Self {
        self.set_metadata_flag = enabled;
        self
    }
}

#[derive(Debug, Clone)]
struct CompiledCredentialPattern {
    kind: String,
    regex: Regex,
}

/// Scans trajectory text and tool calls for leaked API keys, private keys, and
/// bearer tokens, emitting masked evidence (never copying raw secrets into
/// reports) and optionally redacting secrets in place.
#[derive(Debug, Clone)]
pub struct CredentialGuard {
    config: CredentialGuardConfig,
    compiled: Vec<CompiledCredentialPattern>,
}

impl Default for CredentialGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl CredentialGuard {
    /// Creates a [`CredentialGuard`] compiled from [`CredentialGuardConfig::new`].
    #[must_use]
    pub fn new() -> Self {
        Self::from_config(CredentialGuardConfig::new())
            .expect("default credential patterns must compile")
    }

    /// Compiles a [`CredentialGuard`] from an explicit [`CredentialGuardConfig`].
    pub fn from_config(config: CredentialGuardConfig) -> Result<Self> {
        let mut compiled = Vec::with_capacity(config.catalog.patterns.len());
        for spec in &config.catalog.patterns {
            let regex = Regex::new(&spec.regex).map_err(|err| {
                TraceError::InvalidConfig(format!(
                    "invalid credential regex for `{}`: {err}",
                    spec.kind
                ))
            })?;
            compiled.push(CompiledCredentialPattern {
                kind: spec.kind.clone(),
                regex,
            });
        }
        Ok(Self { config, compiled })
    }

    /// Returns the active [`CredentialGuardConfig`].
    #[must_use]
    pub fn config(&self) -> &CredentialGuardConfig {
        &self.config
    }

    /// Scans `text` for credentials and returns `(redacted_text, hits)` where
    /// each hit is `(credential_kind, masked_preview)`.
    #[must_use]
    pub fn scan_and_redact(&self, text: &str) -> (String, Vec<(String, String)>) {
        if text.is_empty() || self.compiled.is_empty() {
            return (text.to_string(), Vec::new());
        }

        let mut current = text.to_string();
        let mut hits = Vec::new();

        for pattern in &self.compiled {
            let mut matched_any = false;
            for m in pattern.regex.find_iter(&current) {
                if !matched_any {
                    hits.push((pattern.kind.clone(), Self::mask_preview(m.as_str())));
                    matched_any = true;
                }
            }
            if matched_any {
                let replacement = format!("[REDACTED:{}]", pattern.kind);
                current = pattern
                    .regex
                    .replace_all(&current, replacement.as_str())
                    .into_owned();
            }
        }

        (current, hits)
    }

    fn mask_preview(secret: &str) -> String {
        let chars: Vec<char> = secret.chars().collect();
        if chars.len() <= 8 {
            "[REDACTED]".to_string()
        } else {
            let prefix: String = chars[..4].iter().collect();
            let suffix: String = chars[chars.len() - 2..].iter().collect();
            format!("{prefix}...{suffix}")
        }
    }

    fn build_finding(
        &self,
        step_idx: usize,
        field: &str,
        kind: &str,
        masked_preview: &str,
    ) -> AuditFinding {
        let message = format!("detected leaked {kind} credential in {field}");
        let finding = match self.config.severity {
            Severity::Critical => AuditFinding::critical(self.rule_id(), message),
            Severity::Warning => AuditFinding::warning(self.rule_id(), message),
        };
        finding
            .with_step(step_idx)
            .with_evidence(format!("{kind}:{masked_preview}"))
    }
}

impl AuditRule for CredentialGuard {
    fn rule_id(&self) -> &'static str {
        "denoise.credentials"
    }

    fn description(&self) -> &'static str {
        "Detects leaked API keys, private keys, and bearer tokens in trajectory steps."
    }

    fn evaluate(&self, trajectory: &Trajectory) -> Vec<AuditFinding> {
        let mut findings = Vec::new();
        for (step_idx, step) in trajectory.steps.iter().enumerate() {
            let (_, content_hits) = self.scan_and_redact(&step.content);
            for (kind, preview) in content_hits {
                findings.push(self.build_finding(step_idx, "content", &kind, &preview));
            }
            if let Some(reasoning) = step.reasoning.as_deref() {
                let (_, reasoning_hits) = self.scan_and_redact(reasoning);
                for (kind, preview) in reasoning_hits {
                    findings.push(self.build_finding(step_idx, "reasoning", &kind, &preview));
                }
            }
            for call in &step.tool_calls {
                let (_, arg_hits) = self.scan_and_redact(&call.arguments);
                for (kind, preview) in arg_hits {
                    findings.push(self.build_finding(
                        step_idx,
                        "tool_call.arguments",
                        &kind,
                        &preview,
                    ));
                }
            }
        }
        findings
    }
}

impl TrajectoryTransform for CredentialGuard {
    fn transform_id(&self) -> &'static str {
        self.rule_id()
    }

    fn description(&self) -> &'static str {
        AuditRule::description(self)
    }

    fn apply(&self, trajectory: &mut Trajectory, report: &mut AuditReport) -> Result<()> {
        let redact = self.config.action == CredentialAction::Redact;
        let mut detected_any = false;
        let mut mutated = false;

        for (step_idx, step) in trajectory.steps.iter_mut().enumerate() {
            let (cleaned, hits) = self.scan_and_redact(&step.content);
            if !hits.is_empty() {
                detected_any = true;
                for (kind, preview) in hits {
                    report.add_finding(self.build_finding(step_idx, "content", &kind, &preview));
                }
                if redact {
                    step.content = cleaned;
                    mutated = true;
                }
            }

            if let Some(reasoning) = step.reasoning.as_mut() {
                let (cleaned_r, hits_r) = self.scan_and_redact(reasoning);
                if !hits_r.is_empty() {
                    detected_any = true;
                    for (kind, preview) in hits_r {
                        report.add_finding(self.build_finding(
                            step_idx,
                            "reasoning",
                            &kind,
                            &preview,
                        ));
                    }
                    if redact {
                        *reasoning = cleaned_r;
                        mutated = true;
                    }
                }
            }

            for call in &mut step.tool_calls {
                let (cleaned_a, hits_a) = self.scan_and_redact(&call.arguments);
                if !hits_a.is_empty() {
                    detected_any = true;
                    for (kind, preview) in hits_a {
                        report.add_finding(self.build_finding(
                            step_idx,
                            "tool_call.arguments",
                            &kind,
                            &preview,
                        ));
                    }
                    if redact {
                        call.arguments = cleaned_a;
                        mutated = true;
                    }
                }
            }
        }

        if detected_any && self.config.set_metadata_flag {
            trajectory
                .metadata
                .insert(CREDENTIAL_FLAGGED_KEY.to_string(), Value::Bool(true));
        }

        if mutated {
            let stripped = report.metrics.stripped_verifier_fields;
            report.metrics = trajectory.metrics();
            report.metrics.stripped_verifier_fields = stripped;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use traceguard_core::Step;

    use super::*;

    #[test]
    fn flags_and_redacts_api_keys_bearer_tokens_and_private_keys() {
        let fake_openai = format!("{}{}", "sk-proj-", "A".repeat(24));
        let fake_bearer = format!("{} {}", "Bearer", "eyJhbGciOiJIUzI1NiJ9.abcdef123456");
        let fake_pem = format!("{}RSA PRIVATE KEY-----", "-----BEGIN ");

        let mut traj = Trajectory::new("cred-1");
        traj.steps = vec![
            Step::tool(Some("c1".to_string()), format!("OPENAI_KEY={fake_openai}")),
            Step::assistant(format!("Header: {fake_bearer}\n{fake_pem}")),
        ];

        let guard = CredentialGuard::from_config(
            CredentialGuardConfig::new()
                .with_action(CredentialAction::Redact)
                .with_severity(Severity::Warning),
        )
        .expect("compile guard");

        let mut report = AuditReport::new(&traj);
        guard
            .apply(&mut traj, &mut report)
            .expect("apply credential guard");

        assert!(report.passed);
        assert_eq!(report.warning_count(), 3);
        assert_eq!(
            traj.metadata.get(CREDENTIAL_FLAGGED_KEY),
            Some(&Value::Bool(true))
        );
        assert!(traj.steps[0].content.contains("[REDACTED:openai_api_key]"));
        assert!(!traj.steps[0].content.contains(&fake_openai));
        assert!(traj.steps[1].content.contains("[REDACTED:bearer_token]"));
        assert!(traj.steps[1].content.contains("[REDACTED:private_key]"));
        // Evidence must never contain the raw leaked secret.
        assert!(report.findings.iter().all(|f| f
            .evidence
            .as_deref()
            .is_none_or(|e| !e.contains(&fake_openai))));
    }

    #[test]
    fn allows_clean_code_and_git_commit_hashes() {
        let mut clean = Trajectory::new("cred-clean");
        clean.steps = vec![
            Step::tool(
                Some("c1".to_string()),
                "commit 9dd9bae5d62f9a11830fb592558dd25b3af4651f41",
            ),
            Step::assistant("Updated auth header helper without hardcoding tokens."),
        ];
        assert!(CredentialGuard::new().evaluate(&clean).is_empty());
    }
}
