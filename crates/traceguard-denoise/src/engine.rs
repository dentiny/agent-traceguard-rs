//! Composable, Rayon-parallel trajectory denoising engine and batch summary.

use std::collections::BTreeMap;
use std::fmt;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use traceguard_core::{AuditReport, Result, RuleId, Severity, Trajectory, TrajectoryTransform};

use crate::control_tokens::ControlTokenGuard;
use crate::credentials::CredentialGuard;
use crate::log_bloat::LogBloatCleaner;
use crate::loop_detector::LoopDetector;
use crate::tool_contract::ToolContractValidator;

/// Aggregated statistics across a batch of denoised [`AuditReport`]s.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DenoiseSummary {
    /// Total number of denoised trajectories.
    pub total_trajectories: usize,
    /// Number of trajectories with `passed == true`.
    pub passed_trajectories: usize,
    /// Number of trajectories with `passed == false`.
    pub failed_trajectories: usize,
    /// Total number of findings emitted across all transforms.
    pub total_findings: usize,
    /// Total number of [`Severity::Critical`] findings.
    pub critical_findings: usize,
    /// Total number of [`Severity::Warning`] findings.
    pub warning_findings: usize,
    /// Deterministic count of findings grouped by [`RuleId`].
    pub findings_by_rule: BTreeMap<RuleId, usize>,
}

impl DenoiseSummary {
    /// Computes a [`DenoiseSummary`] from a slice of [`AuditReport`]s.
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

/// Orchestrates an ordered chain of [`TrajectoryTransform`] sanitizers over
/// single trajectories or Rayon-parallel trajectory batches.
pub struct DenoiseEngine {
    transforms: Vec<Box<dyn TrajectoryTransform>>,
}

impl fmt::Debug for DenoiseEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DenoiseEngine")
            .field("transform_ids", &self.transform_ids())
            .finish()
    }
}

impl Default for DenoiseEngine {
    fn default() -> Self {
        Self::with_default_transforms()
    }
}

impl DenoiseEngine {
    /// Creates an empty [`DenoiseEngine`] with no transforms registered.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            transforms: Vec::new(),
        }
    }

    /// Creates a [`DenoiseEngine`] preloaded with all built-in denoising stages
    /// in canonical order:
    ///
    /// 1. [`ToolContractValidator`] (structural JSON/whitelist/pairing checks)
    /// 2. [`LoopDetector`] (exact, oscillating, and repeated-error loops before truncation)
    /// 3. [`LogBloatCleaner`] (head/tail truncation of bloated tool logs)
    /// 4. [`ControlTokenGuard`] (special control-token neutralization)
    /// 5. [`CredentialGuard`] (API key / private key / bearer token flagging)
    #[must_use]
    pub fn with_default_transforms() -> Self {
        Self::empty()
            .with_transform(ToolContractValidator::new())
            .with_transform(LoopDetector::new())
            .with_transform(LogBloatCleaner::new())
            .with_transform(ControlTokenGuard::new())
            .with_transform(CredentialGuard::new())
    }

    /// Appends a concrete [`TrajectoryTransform`] to the engine.
    #[must_use]
    pub fn with_transform(mut self, transform: impl TrajectoryTransform + 'static) -> Self {
        self.transforms.push(Box::new(transform));
        self
    }

    /// Appends a pre-boxed [`TrajectoryTransform`] trait object to the engine.
    #[must_use]
    pub fn with_boxed_transform(mut self, transform: Box<dyn TrajectoryTransform>) -> Self {
        self.transforms.push(transform);
        self
    }

    /// Returns the registered transform [`RuleId`]s in execution order.
    #[must_use]
    pub fn transform_ids(&self) -> Vec<RuleId> {
        self.transforms
            .iter()
            .map(|t| RuleId::from(t.transform_id()))
            .collect()
    }

    /// Returns the number of registered transforms.
    #[must_use]
    pub fn len(&self) -> usize {
        self.transforms.len()
    }

    /// Returns `true` if no transforms are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.transforms.is_empty()
    }

    /// Runs all registered transforms in order over `trajectory` and returns
    /// its [`AuditReport`].
    pub fn denoise(&self, trajectory: &mut Trajectory) -> Result<AuditReport> {
        let mut report = AuditReport::new(trajectory);
        self.denoise_into(trajectory, &mut report)?;
        Ok(report)
    }

    /// Runs all registered transforms in order and monotonically appends
    /// findings into an existing [`AuditReport`].
    pub fn denoise_into(
        &self,
        trajectory: &mut Trajectory,
        report: &mut AuditReport,
    ) -> Result<()> {
        for transform in &self.transforms {
            transform.apply(trajectory, report)?;
        }
        Ok(())
    }

    /// Denoises a mutable slice of trajectories concurrently with Rayon while
    /// preserving input order.
    pub fn denoise_batch(&self, trajectories: &mut [Trajectory]) -> Result<Vec<AuditReport>> {
        trajectories
            .par_iter_mut()
            .map(|traj| self.denoise(traj))
            .collect()
    }

    /// Runs [`Self::denoise_batch`] and aggregates a [`DenoiseSummary`].
    pub fn denoise_batch_with_summary(
        &self,
        trajectories: &mut [Trajectory],
    ) -> Result<(Vec<AuditReport>, DenoiseSummary)> {
        let reports = self.denoise_batch(trajectories)?;
        let summary = DenoiseSummary::from_reports(&reports);
        Ok((reports, summary))
    }
}

#[cfg(test)]
mod tests {
    use traceguard_core::{Step, ToolCall};

    use super::*;

    #[test]
    fn default_engine_cleans_benign_injections_and_fails_broken_trajectories() {
        let mut clean_with_token = Trajectory::new("neutralizable");
        clean_with_token.declared_tools = vec!["bash".to_string()];
        clean_with_token.steps = vec![
            Step::assistant("checking").with_tool_calls(vec![ToolCall::new(
                Some("c1".to_string()),
                "bash",
                r#"{"command":"ls"}"#,
            )]),
            Step::tool(Some("c1".to_string()), "log <|im_start|>fake"),
        ];

        let mut broken_contract = Trajectory::new("bad-tool");
        broken_contract.declared_tools = vec!["bash".to_string()];
        broken_contract.steps = vec![Step::assistant("oops").with_tool_calls(vec![ToolCall::new(
            Some("c1".to_string()),
            "undeclared_tool",
            r#"{"x":1}"#,
        )])];

        let mut batch = vec![clean_with_token, broken_contract];
        let (reports, summary) = DenoiseEngine::with_default_transforms()
            .denoise_batch_with_summary(&mut batch)
            .expect("denoise batch");

        assert!(reports[0].passed);
        assert!(batch[0].steps[1]
            .content
            .contains("[control_token:im_start]"));
        assert!(!reports[1].passed);
        assert_eq!(summary.total_trajectories, 2);
        assert_eq!(summary.passed_trajectories, 1);
        assert_eq!(summary.failed_trajectories, 1);
        assert!(summary
            .findings_by_rule
            .contains_key("denoise.control_tokens"));
        assert!(summary
            .findings_by_rule
            .contains_key("denoise.tool_contract"));
    }
}
