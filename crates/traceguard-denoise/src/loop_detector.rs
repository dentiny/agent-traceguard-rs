//! Detection of stuck agent loops: exact repeats, `A -> B -> A -> B`
//! oscillations, and consecutive identical normalized tool errors.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use traceguard_core::{
    AuditFinding, AuditReport, AuditRule, Result, Role, Severity, Step, ToolCall, Trajectory,
    TrajectoryTransform,
};

/// Serializable thresholds and severity configuration for [`LoopDetector`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoopDetectorConfig {
    /// Minimum consecutive identical tool-call steps (`A, A, A, A`) to flag.
    /// Set to `0` to disable exact-repeat detection (default: `4`).
    pub exact_repeat_threshold: usize,
    /// Minimum consecutive `A -> B` cycles (`A, B, A, B, A, B`) to flag.
    /// Set to `0` to disable oscillation detection (default: `3`).
    pub oscillation_cycles: usize,
    /// Minimum consecutive [`Role::Tool`] error outputs with identical
    /// normalized error signatures to flag. Set to `0` to disable (default: `4`).
    pub error_repeat_threshold: usize,
    /// Severity attached to detected loop findings (default: [`Severity::Critical`]).
    pub severity: Severity,
}

impl Default for LoopDetectorConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl LoopDetectorConfig {
    /// Creates a [`LoopDetectorConfig`] with recommended defaults (`4` exact
    /// repeats, `3` oscillation cycles, `4` repeated errors, `Critical`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            exact_repeat_threshold: 4,
            oscillation_cycles: 3,
            error_repeat_threshold: 4,
            severity: Severity::Critical,
        }
    }

    /// Sets the exact consecutive repeat threshold (`0` disables).
    #[must_use]
    pub fn with_exact_repeat_threshold(mut self, threshold: usize) -> Self {
        self.exact_repeat_threshold = threshold;
        self
    }

    /// Sets the minimum `A -> B` oscillation cycle count (`0` disables).
    #[must_use]
    pub fn with_oscillation_cycles(mut self, cycles: usize) -> Self {
        self.oscillation_cycles = cycles;
        self
    }

    /// Sets the consecutive normalized tool-error repeat threshold (`0` disables).
    #[must_use]
    pub fn with_error_repeat_threshold(mut self, threshold: usize) -> Self {
        self.error_repeat_threshold = threshold;
        self
    }

    /// Sets the [`Severity`] emitted for loop findings.
    #[must_use]
    pub fn with_severity(mut self, severity: Severity) -> Self {
        self.severity = severity;
        self
    }
}

/// Canonicalizer producing deterministic fingerprints for assistant tool calls
/// and normalized tool error messages.
#[derive(Debug, Clone)]
struct StepFingerprinter {
    error_markers: Vec<String>,
}

impl Default for StepFingerprinter {
    fn default() -> Self {
        Self::new()
    }
}

impl StepFingerprinter {
    fn new() -> Self {
        Self {
            error_markers: [
                "error",
                "traceback",
                "exception",
                "failed",
                "errno",
                "exit code",
                "command not found",
                "permission denied",
                "no such file",
                "panic",
                "fatal:",
            ]
            .iter()
            .map(|s| (*s).to_string())
            .collect(),
        }
    }

    fn action_signature(&self, step: &Step) -> Option<String> {
        if step.role != Role::Assistant || step.tool_calls.is_empty() {
            return None;
        }
        let parts: Vec<String> = step
            .tool_calls
            .iter()
            .map(Self::canonical_tool_call)
            .collect();
        Some(parts.join(" && "))
    }

    fn normalized_error_signature(&self, step: &Step) -> Option<String> {
        if step.role != Role::Tool {
            return None;
        }
        let trimmed = step.content.trim();
        if trimmed.is_empty() {
            return None;
        }
        let lowered = trimmed.to_ascii_lowercase();
        let looks_like_error = self
            .error_markers
            .iter()
            .any(|marker| lowered.contains(marker.as_str()));
        if !looks_like_error {
            return None;
        }

        // Normalize volatile digits (timestamps, line numbers, PIDs) and collapse whitespace.
        let mut normalized = String::with_capacity(lowered.len().min(256));
        let mut prev_space = false;
        let mut prev_digit = false;
        for ch in lowered.chars().take(512) {
            if ch.is_ascii_digit() {
                if !prev_digit {
                    normalized.push('#');
                    prev_digit = true;
                }
                prev_space = false;
            } else if ch.is_whitespace() {
                if !prev_space && !normalized.is_empty() {
                    normalized.push(' ');
                    prev_space = true;
                }
                prev_digit = false;
            } else {
                normalized.push(ch);
                prev_space = false;
                prev_digit = false;
            }
        }
        let result = normalized.trim().to_string();
        (!result.is_empty()).then_some(result)
    }

    fn canonical_tool_call(call: &ToolCall) -> String {
        let canonical_args = match call.parsed_arguments() {
            Ok(value) => Self::canonicalize_json(&value).to_string(),
            Err(_) => call.arguments.trim().to_string(),
        };
        format!("{}({canonical_args})", call.name.trim())
    }

    fn canonicalize_json(value: &Value) -> Value {
        match value {
            Value::Object(map) => {
                let sorted: BTreeMap<String, Value> = map
                    .iter()
                    .map(|(k, v)| (k.clone(), Self::canonicalize_json(v)))
                    .collect();
                Value::Object(sorted.into_iter().collect())
            }
            Value::Array(items) => {
                Value::Array(items.iter().map(Self::canonicalize_json).collect())
            }
            other => other.clone(),
        }
    }
}

/// Detects stuck agent rollouts exhibiting exact tool-call loops,
/// `A -> B -> A -> B` oscillations, or consecutive identical normalized tool
/// errors.
#[derive(Debug, Clone, Default)]
pub struct LoopDetector {
    config: LoopDetectorConfig,
    fingerprinter: StepFingerprinter,
}

impl LoopDetector {
    /// Creates a [`LoopDetector`] with [`LoopDetectorConfig::new`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a [`LoopDetector`] from an explicit [`LoopDetectorConfig`].
    #[must_use]
    pub fn from_config(config: LoopDetectorConfig) -> Self {
        Self {
            config,
            fingerprinter: StepFingerprinter::new(),
        }
    }

    /// Returns the active [`LoopDetectorConfig`].
    #[must_use]
    pub fn config(&self) -> &LoopDetectorConfig {
        &self.config
    }

    fn make_finding(&self, message: String, step_idx: usize, evidence: String) -> AuditFinding {
        let finding = match self.config.severity {
            Severity::Critical => AuditFinding::critical(self.rule_id(), message),
            Severity::Warning => AuditFinding::warning(self.rule_id(), message),
        };
        finding.with_step(step_idx).with_evidence(evidence)
    }

    fn detect_exact_repeats(&self, actions: &[(usize, String)], findings: &mut Vec<AuditFinding>) {
        let threshold = self.config.exact_repeat_threshold;
        if threshold < 2 || actions.len() < threshold {
            return;
        }

        let mut i = 0;
        while i < actions.len() {
            let mut end = i + 1;
            while end < actions.len() && actions[end].1 == actions[i].1 {
                end += 1;
            }
            let streak = end - i;
            if streak >= threshold {
                let trigger_step = actions[i + threshold - 1].0;
                findings.push(self.make_finding(
                    format!(
                        "detected exact tool-call loop ({streak} consecutive identical invocations)"
                    ),
                    trigger_step,
                    actions[i].1.clone(),
                ));
            }
            i = end;
        }
    }

    fn detect_oscillations(&self, actions: &[(usize, String)], findings: &mut Vec<AuditFinding>) {
        let min_cycles = self.config.oscillation_cycles;
        let min_len = min_cycles.saturating_mul(2);
        if min_cycles < 2 || actions.len() < min_len {
            return;
        }

        let mut i = 0;
        while i + min_len <= actions.len() {
            let a = &actions[i].1;
            let b = &actions[i + 1].1;
            if a == b {
                i += 1;
                continue;
            }

            let mut end = i + 2;
            while end < actions.len() {
                let expected = if (end - i) % 2 == 0 { a } else { b };
                if &actions[end].1 == expected {
                    end += 1;
                } else {
                    break;
                }
            }

            let cycles = (end - i) / 2;
            if cycles >= min_cycles {
                let trigger_step = actions[i + min_len - 1].0;
                findings.push(self.make_finding(
                    format!(
                        "detected oscillating A->B tool-call loop ({cycles} consecutive cycles)"
                    ),
                    trigger_step,
                    format!("{a} <-> {b}"),
                ));
                i = end;
            } else {
                i += 1;
            }
        }
    }

    fn detect_repeated_errors(&self, trajectory: &Trajectory, findings: &mut Vec<AuditFinding>) {
        let threshold = self.config.error_repeat_threshold;
        if threshold < 2 {
            return;
        }

        let mut streak_sig: Option<String> = None;
        let mut streak_len: usize = 0;
        let mut trigger_step: usize = 0;
        let mut reported = false;

        for (step_idx, step) in trajectory.steps.iter().enumerate() {
            if step.role != Role::Tool {
                continue;
            }
            match self.fingerprinter.normalized_error_signature(step) {
                Some(sig) => {
                    if streak_sig.as_deref() == Some(sig.as_str()) {
                        streak_len += 1;
                    } else {
                        if reported {
                            if let Some(prev) = streak_sig.take() {
                                findings.push(self.make_finding(
                                    format!(
                                        "detected repeated normalized tool error ({streak_len} consecutive failures)"
                                    ),
                                    trigger_step,
                                    prev,
                                ));
                            }
                        }
                        streak_sig = Some(sig);
                        streak_len = 1;
                        reported = false;
                    }
                    if streak_len == threshold {
                        trigger_step = step_idx;
                        reported = true;
                    }
                }
                None => {
                    if reported {
                        if let Some(prev) = streak_sig.take() {
                            findings.push(self.make_finding(
                                format!(
                                    "detected repeated normalized tool error ({streak_len} consecutive failures)"
                                ),
                                trigger_step,
                                prev,
                            ));
                        }
                    }
                    streak_sig = None;
                    streak_len = 0;
                    reported = false;
                }
            }
        }

        if reported {
            if let Some(prev) = streak_sig {
                findings.push(self.make_finding(
                    format!(
                        "detected repeated normalized tool error ({streak_len} consecutive failures)"
                    ),
                    trigger_step,
                    prev,
                ));
            }
        }
    }
}

impl AuditRule for LoopDetector {
    fn rule_id(&self) -> &'static str {
        "denoise.loop_detector"
    }

    fn description(&self) -> &'static str {
        "Detects stuck agent loops: exact repeats, A->B oscillations, and repeated tool errors."
    }

    fn evaluate(&self, trajectory: &Trajectory) -> Vec<AuditFinding> {
        let mut findings = Vec::new();
        let actions: Vec<(usize, String)> = trajectory
            .steps
            .iter()
            .enumerate()
            .filter_map(|(idx, step)| {
                self.fingerprinter
                    .action_signature(step)
                    .map(|sig| (idx, sig))
            })
            .collect();

        self.detect_exact_repeats(&actions, &mut findings);
        self.detect_oscillations(&actions, &mut findings);
        self.detect_repeated_errors(trajectory, &mut findings);
        findings
    }
}

impl TrajectoryTransform for LoopDetector {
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

    fn bash_step(cmd: &str) -> Step {
        Step::assistant("run").with_tool_calls(vec![ToolCall::new(
            Some("c1".to_string()),
            "bash",
            serde_json::json!({ "command": cmd }).to_string(),
        )])
    }

    #[test]
    fn flags_exact_repeat_and_ab_oscillation_loops() {
        let mut exact = Trajectory::new("exact-loop");
        exact.steps = vec![
            bash_step("pytest -q"),
            bash_step("pytest -q"),
            bash_step("pytest -q"),
            bash_step("pytest -q"),
        ];
        assert_eq!(LoopDetector::new().evaluate(&exact).len(), 1);

        let mut osc = Trajectory::new("osc-loop");
        osc.steps = vec![
            bash_step("make build"),
            bash_step("pytest -q"),
            bash_step("make build"),
            bash_step("pytest -q"),
            bash_step("make build"),
            bash_step("pytest -q"),
        ];
        assert_eq!(LoopDetector::new().evaluate(&osc).len(), 1);
    }

    #[test]
    fn flags_repeated_normalized_errors_and_allows_distinct_commands() {
        let mut err_loop = Trajectory::new("err-loop");
        err_loop.steps = vec![
            bash_step("python run1.py"),
            Step::tool(
                Some("c1".to_string()),
                "12:00:01 Error line 10: missing foo",
            ),
            bash_step("python run2.py"),
            Step::tool(
                Some("c1".to_string()),
                "12:00:05 Error line 14: missing foo",
            ),
            bash_step("python run3.py"),
            Step::tool(
                Some("c1".to_string()),
                "12:00:09 Error line 22: missing foo",
            ),
            bash_step("python run4.py"),
            Step::tool(
                Some("c1".to_string()),
                "12:00:13 Error line 31: missing foo",
            ),
        ];
        assert_eq!(LoopDetector::new().evaluate(&err_loop).len(), 1);

        let mut clean = Trajectory::new("clean-dev");
        clean.steps = vec![
            bash_step("ls src/"),
            Step::tool(Some("c1".to_string()), "math.py"),
            bash_step("cat src/math.py"),
            Step::tool(Some("c1".to_string()), "def add(a, b): return a + b"),
            bash_step("pytest -q"),
            Step::tool(Some("c1".to_string()), "1 passed"),
            bash_step("git status"),
            Step::tool(Some("c1".to_string()), "nothing to commit"),
        ];
        assert!(LoopDetector::new().evaluate(&clean).is_empty());
    }
}
