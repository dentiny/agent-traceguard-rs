//! Non-destructive audit findings and monotonic audit reports.

use std::borrow::Borrow;
use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::trajectory::{Trajectory, TrajectoryMetrics};

/// Strongly-typed, stable machine-readable identifier for an audit rule or
/// trajectory transform (for example, `"audit.test_tampering"`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct RuleId(String);

impl RuleId {
    /// Creates a new [`RuleId`].
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// Returns the underlying identifier string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl AsRef<str> for RuleId {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl Borrow<str> for RuleId {
    fn borrow(&self) -> &str {
        self.as_str()
    }
}

impl fmt::Display for RuleId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<&str> for RuleId {
    fn from(value: &str) -> Self {
        Self(value.to_string())
    }
}

impl From<String> for RuleId {
    fn from(value: String) -> Self {
        Self(value)
    }
}

impl PartialEq<str> for RuleId {
    fn eq(&self, other: &str) -> bool {
        self.0 == other
    }
}

impl PartialEq<&str> for RuleId {
    fn eq(&self, other: &&str) -> bool {
        self.0 == *other
    }
}

/// Severity level for an [`AuditFinding`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Severity {
    /// Advisory signal recorded in the report without failing the trajectory.
    Warning,
    /// Blocking violation that permanently marks the trajectory as `passed = false`.
    Critical,
}

/// A single structured diagnostic emitted by an audit rule or transform.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditFinding {
    /// Stable identifier of the rule or transform that emitted this finding.
    pub rule_id: RuleId,
    /// Severity determining whether this finding blocks training eligibility.
    pub severity: Severity,
    /// Zero-based index into `Trajectory::steps`, if localized to a single step.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_index: Option<usize>,
    /// Human-readable description of the issue.
    pub message: String,
    /// Optional snippet or matched artifact supporting audit review.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<String>,
}

/// Alias for [`AuditFinding`].
pub type Finding = AuditFinding;

impl AuditFinding {
    /// Creates an [`AuditFinding`] with explicit [`Severity`].
    #[must_use]
    pub fn new(rule_id: impl Into<RuleId>, severity: Severity, message: impl Into<String>) -> Self {
        Self {
            rule_id: rule_id.into(),
            severity,
            step_index: None,
            message: message.into(),
            evidence: None,
        }
    }

    /// Creates a [`Severity::Critical`] finding.
    #[must_use]
    pub fn critical(rule_id: impl Into<RuleId>, message: impl Into<String>) -> Self {
        Self::new(rule_id, Severity::Critical, message)
    }

    /// Creates a [`Severity::Warning`] finding.
    #[must_use]
    pub fn warning(rule_id: impl Into<RuleId>, message: impl Into<String>) -> Self {
        Self::new(rule_id, Severity::Warning, message)
    }

    /// Associates this finding with a specific step index.
    #[must_use]
    pub fn with_step(mut self, step_index: usize) -> Self {
        self.step_index = Some(step_index);
        self
    }

    /// Attaches supporting evidence text to this finding.
    #[must_use]
    pub fn with_evidence(mut self, evidence: impl Into<String>) -> Self {
        self.evidence = Some(evidence.into());
        self
    }
}

/// Non-destructive audit report for a single [`Trajectory`].
///
/// # Monotonic Invariant
///
/// Once [`AuditReport::passed`] becomes `false`, no subsequent call to
/// [`AuditReport::add_finding`], [`AuditReport::add_findings`], or
/// [`AuditReport::merge`] can ever flip it back to `true`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditReport {
    /// Identifier of the audited trajectory.
    pub trajectory_id: String,
    /// Whether the trajectory passed all critical checks so far.
    pub passed: bool,
    /// Ordered list of findings recorded across all stages.
    pub findings: Vec<AuditFinding>,
    /// Structural metrics captured for the trajectory.
    pub metrics: TrajectoryMetrics,
}

impl AuditReport {
    /// Initializes a passing [`AuditReport`] with metrics computed from `trajectory`.
    #[must_use]
    pub fn new(trajectory: &Trajectory) -> Self {
        Self {
            trajectory_id: trajectory.id.clone(),
            passed: true,
            findings: Vec::new(),
            metrics: trajectory.metrics(),
        }
    }

    /// Appends a finding, monotonically setting `passed = false` on [`Severity::Critical`].
    pub fn add_finding(&mut self, finding: AuditFinding) {
        if finding.severity == Severity::Critical {
            self.passed = false;
        }
        self.findings.push(finding);
    }

    /// Appends multiple findings while preserving the monotonic `passed` invariant.
    pub fn add_findings(&mut self, findings: impl IntoIterator<Item = AuditFinding>) {
        for finding in findings {
            self.add_finding(finding);
        }
    }

    /// Explicitly marks the report as failed without clearing existing findings.
    pub fn mark_failed(&mut self) {
        self.passed = false;
    }

    /// Merges another report into `self` monotonically (`self.passed &= other.passed`).
    pub fn merge(&mut self, other: Self) {
        self.passed = self.passed && other.passed;
        self.metrics.stripped_verifier_fields += other.metrics.stripped_verifier_fields;
        self.add_findings(other.findings);
    }

    /// Recomputes structural [`TrajectoryMetrics`] from `trajectory` after an
    /// in-place transform while preserving accumulated `stripped_verifier_fields`.
    pub fn refresh_metrics(&mut self, trajectory: &Trajectory) {
        let stripped = self.metrics.stripped_verifier_fields;
        self.metrics = trajectory.metrics();
        self.metrics.stripped_verifier_fields = stripped;
    }

    /// Counts recorded [`Severity::Critical`] findings.
    #[must_use]
    pub fn critical_count(&self) -> usize {
        self.findings
            .iter()
            .filter(|finding| finding.severity == Severity::Critical)
            .count()
    }

    /// Counts recorded [`Severity::Warning`] findings.
    #[must_use]
    pub fn warning_count(&self) -> usize {
        self.findings
            .iter()
            .filter(|finding| finding.severity == Severity::Warning)
            .count()
    }
}

/// Aggregated statistics across a batch of [`AuditReport`]s.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchSummary {
    /// Total number of trajectories processed.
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
    /// Total verifier/grader/oracle metadata fields stripped across the batch.
    pub total_stripped_verifier_fields: usize,
    /// Deterministic count of findings grouped by [`RuleId`].
    pub findings_by_rule: BTreeMap<RuleId, usize>,
}

impl BatchSummary {
    /// Computes a [`BatchSummary`] from a slice of [`AuditReport`]s.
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
            summary.total_stripped_verifier_fields += report.metrics.stripped_verifier_fields;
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
