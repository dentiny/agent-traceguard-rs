//! Composable, Rayon-parallel trajectory denoising engine and batch summary.

use std::fmt;

use rayon::prelude::*;
use traceguard_core::{
    AuditReport, AuditRule, BatchSummary, Result, RuleId, RuleTransform, Trajectory,
    TrajectoryTransform,
};

use crate::control_tokens::ControlTokenGuard;
use crate::credentials::CredentialGuard;
use crate::log_bloat::LogBloatCleaner;
use crate::loop_detector::LoopDetector;
use crate::tool_contract::ToolContractValidator;

/// Aggregated statistics across a batch of denoised [`AuditReport`]s.
pub type DenoiseSummary = BatchSummary;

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

    /// Wraps a read-only [`AuditRule`] in [`RuleTransform`] and appends it to the engine.
    #[must_use]
    pub fn with_rule(self, rule: impl AuditRule + 'static) -> Self {
        self.with_transform(RuleTransform::new(rule))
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
