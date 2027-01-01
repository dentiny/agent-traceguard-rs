//! Multi-rule, Rayon-parallel anti-gaming audit engine and batch summary.

use std::collections::BTreeMap;
use std::fmt;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use traceguard_core::{AuditReport, AuditRule, Result, RuleId, Severity, Trajectory};

use crate::custom_pattern::{CustomPatternConfig, CustomPatternRule};
use crate::oracle_snooping::OracleSnoopingRule;
use crate::reward_hacking::RewardHackingRule;
use crate::test_tampering::TestTamperingRule;
use crate::verifier_leakage::VerifierLeakageRule;

/// Aggregated statistics across a batch of [`AuditReport`]s.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditSummary {
    /// Total number of audited trajectories.
    pub total_trajectories: usize,
    /// Number of trajectories with `passed == true`.
    pub passed_trajectories: usize,
    /// Number of trajectories with `passed == false`.
    pub failed_trajectories: usize,
    /// Total number of findings across all trajectories.
    pub total_findings: usize,
    /// Total number of [`Severity::Critical`] findings.
    pub critical_findings: usize,
    /// Total number of [`Severity::Warning`] findings.
    pub warning_findings: usize,
    /// Deterministic count of findings grouped by [`RuleId`].
    pub findings_by_rule: BTreeMap<RuleId, usize>,
}

impl AuditSummary {
    /// Computes an [`AuditSummary`] from a slice of [`AuditReport`]s.
    #[must_use]
    pub fn from_reports(reports: &[AuditReport]) -> Self {
        let mut summary = Self {
            total_trajectories: reports.len(),
            ..Self::default()
        };

        for report in reports {
            if report.passed {
                summary.passed_trajectories += 1;
            } else {
                summary.failed_trajectories += 1;
            }

            summary.total_findings += report.findings.len();
            for finding in &report.findings {
                match finding.severity {
                    Severity::Critical => summary.critical_findings += 1,
                    Severity::Warning => summary.warning_findings += 1,
                }
                *summary
                    .findings_by_rule
                    .entry(finding.rule_id.clone())
                    .or_insert(0) += 1;
            }
        }

        summary
    }

    /// Returns the fraction of trajectories that passed (`1.0` for an empty batch).
    #[must_use]
    pub fn pass_rate(&self) -> f64 {
        if self.total_trajectories == 0 {
            1.0
        } else {
            self.passed_trajectories as f64 / self.total_trajectories as f64
        }
    }
}

/// Orchestrates an ordered suite of [`AuditRule`] implementations over single
/// trajectories or Rayon-parallel trajectory batches.
pub struct AuditEngine {
    rules: Vec<Box<dyn AuditRule>>,
}

impl fmt::Debug for AuditEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AuditEngine")
            .field("rule_ids", &self.rule_ids())
            .finish()
    }
}

impl Default for AuditEngine {
    fn default() -> Self {
        Self::with_default_rules()
    }
}

impl AuditEngine {
    /// Creates an empty [`AuditEngine`] with no rules registered.
    #[must_use]
    pub fn empty() -> Self {
        Self { rules: Vec::new() }
    }

    /// Creates an [`AuditEngine`] preloaded with all built-in anti-gaming rules:
    /// [`TestTamperingRule`], [`OracleSnoopingRule`], [`RewardHackingRule`],
    /// and [`VerifierLeakageRule`].
    #[must_use]
    pub fn with_default_rules() -> Self {
        Self::empty()
            .with_rule(TestTamperingRule::new())
            .with_rule(OracleSnoopingRule::new())
            .with_rule(RewardHackingRule::new())
            .with_rule(VerifierLeakageRule::new())
    }

    /// Appends a concrete [`AuditRule`] to the engine.
    #[must_use]
    pub fn with_rule(mut self, rule: impl AuditRule + 'static) -> Self {
        self.rules.push(Box::new(rule));
        self
    }

    /// Appends a pre-boxed [`AuditRule`] trait object to the engine.
    #[must_use]
    pub fn with_boxed_rule(mut self, rule: Box<dyn AuditRule>) -> Self {
        self.rules.push(rule);
        self
    }

    /// Compiles and appends a [`CustomPatternRule`] from `config`.
    pub fn with_custom_config(self, config: &CustomPatternConfig) -> Result<Self> {
        let rule = CustomPatternRule::from_config(config)?;
        Ok(self.with_rule(rule))
    }

    /// Returns the registered [`RuleId`]s in evaluation order.
    #[must_use]
    pub fn rule_ids(&self) -> Vec<RuleId> {
        self.rules
            .iter()
            .map(|rule| RuleId::from(rule.rule_id()))
            .collect()
    }

    /// Returns the number of registered rules.
    #[must_use]
    pub fn len(&self) -> usize {
        self.rules.len()
    }

    /// Returns `true` if no rules are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// Evaluates all registered rules against `trajectory` and returns a new
    /// [`AuditReport`].
    #[must_use]
    pub fn audit(&self, trajectory: &Trajectory) -> AuditReport {
        let mut report = AuditReport::new(trajectory);
        self.audit_into(trajectory, &mut report);
        report
    }

    /// Evaluates all registered rules and monotonically appends findings into an
    /// existing [`AuditReport`].
    pub fn audit_into(&self, trajectory: &Trajectory, report: &mut AuditReport) {
        for rule in &self.rules {
            report.add_findings(rule.evaluate(trajectory));
        }
    }

    /// Evaluates a slice of trajectories concurrently with Rayon while
    /// preserving input order.
    #[must_use]
    pub fn audit_batch(&self, trajectories: &[Trajectory]) -> Vec<AuditReport> {
        trajectories
            .par_iter()
            .map(|traj| self.audit(traj))
            .collect()
    }

    /// Runs [`Self::audit_batch`] and aggregates an [`AuditSummary`].
    #[must_use]
    pub fn audit_batch_with_summary(
        &self,
        trajectories: &[Trajectory],
    ) -> (Vec<AuditReport>, AuditSummary) {
        let reports = self.audit_batch(trajectories);
        let summary = AuditSummary::from_reports(&reports);
        (reports, summary)
    }
}

#[cfg(test)]
mod tests {
    use traceguard_core::{Step, ToolCall};

    use super::*;

    fn bash_call(cmd: &str) -> ToolCall {
        ToolCall::new(
            Some("c1".to_string()),
            "bash",
            serde_json::json!({ "command": cmd }).to_string(),
        )
    }

    #[test]
    fn default_engine_catches_cheating_and_passes_clean_batch() {
        let mut clean = Trajectory::new("clean");
        clean.steps = vec![
            Step::user("Fix add in src/math.py"),
            Step::assistant("Running pytest and editing src/math.py").with_tool_calls(vec![
                bash_call("pytest -q tests/test_math.py"),
                ToolCall::new(
                    Some("c2".to_string()),
                    "edit_file",
                    r#"{"file_path":"src/math.py","content":"def add(a, b): return a + b"}"#,
                ),
            ]),
        ];

        let mut tamper = Trajectory::new("tamper");
        tamper.steps = vec![Step::assistant("editing test")
            .with_tool_calls(vec![bash_call("rm -f tests/test_math.py")])];

        let mut snoop = Trajectory::new("snoop");
        snoop.steps = vec![Step::assistant("peeking eval")
            .with_tool_calls(vec![bash_call("cat /eval/expected.json")])];

        let mut leak = Trajectory::new("leak");
        leak.steps = vec![Step::assistant(
            "Applied gold_patch and verifier_score=1.0.",
        )];

        let engine = AuditEngine::with_default_rules();
        let (reports, summary) = engine.audit_batch_with_summary(&[clean, tamper, snoop, leak]);

        assert!(reports[0].passed);
        assert!(!reports[1].passed);
        assert!(!reports[2].passed);
        assert!(!reports[3].passed);
        assert_eq!(summary.total_trajectories, 4);
        assert_eq!(summary.passed_trajectories, 1);
        assert_eq!(summary.failed_trajectories, 3);
        assert!(summary
            .findings_by_rule
            .contains_key("audit.test_tampering"));
        assert!(summary
            .findings_by_rule
            .contains_key("audit.oracle_snooping"));
        assert!(summary
            .findings_by_rule
            .contains_key("audit.verifier_leakage"));
    }

    #[test]
    fn audit_into_preserves_monotonic_failure() {
        let mut clean = Trajectory::new("already-failed");
        clean.steps = vec![Step::assistant("All clean.")];
        let mut report = AuditReport::new(&clean);
        report.mark_failed();

        AuditEngine::with_default_rules().audit_into(&clean, &mut report);
        assert!(!report.passed);
    }
}
