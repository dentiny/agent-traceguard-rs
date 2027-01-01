//! End-to-end orchestration pipeline combining verifier stripping, anti-gaming
//! auditing, trajectory denoising, and supervised-span noise detection.

use std::collections::BTreeMap;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use traceguard_audit::AuditEngine;
use traceguard_contract::SupervisedNoiseDetector;
use traceguard_core::{
    AuditReport, AuditRule, Result, RuleId, Severity, Trajectory, TrajectoryTransform,
    VerifierStripper,
};
use traceguard_denoise::DenoiseEngine;

/// Serializable stage toggles controlling [`TraceGuardPipeline`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PipelineConfig {
    /// Stage 1: fail-closed stripping of verifier/grader/oracle metadata keys
    /// (default: `true`).
    pub enable_verifier_strip: bool,
    /// Stage 2: anti-gaming audit rules via [`AuditEngine`] (default: `true`).
    pub enable_audit: bool,
    /// Stage 3: structural validation, loop detection, log truncation, control
    /// token neutralization, and credential scanning via [`DenoiseEngine`]
    /// (default: `true`).
    pub enable_denoise: bool,
    /// Stage 4: supervised assistant hex/Base64 noise detection via
    /// [`SupervisedNoiseDetector`] (default: `true`).
    pub enable_supervised_noise: bool,
    /// Stop running subsequent stages as soon as `report.passed` becomes `false`
    /// (default: `false`, so all stages emit complete diagnostic findings).
    pub stop_on_critical_failure: bool,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl PipelineConfig {
    /// Creates a [`PipelineConfig`] with all 4 stages enabled and full
    /// non-short-circuiting diagnostics.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            enable_verifier_strip: true,
            enable_audit: true,
            enable_denoise: true,
            enable_supervised_noise: true,
            stop_on_critical_failure: false,
        }
    }

    /// Toggles Stage 1 (`VerifierStripper`).
    #[must_use]
    pub const fn with_verifier_strip(mut self, enabled: bool) -> Self {
        self.enable_verifier_strip = enabled;
        self
    }

    /// Toggles Stage 2 (`AuditEngine`).
    #[must_use]
    pub const fn with_audit(mut self, enabled: bool) -> Self {
        self.enable_audit = enabled;
        self
    }

    /// Toggles Stage 3 (`DenoiseEngine`).
    #[must_use]
    pub const fn with_denoise(mut self, enabled: bool) -> Self {
        self.enable_denoise = enabled;
        self
    }

    /// Toggles Stage 4 (`SupervisedNoiseDetector`).
    #[must_use]
    pub const fn with_supervised_noise(mut self, enabled: bool) -> Self {
        self.enable_supervised_noise = enabled;
        self
    }

    /// Enables or disables early short-circuiting after a critical failure.
    #[must_use]
    pub const fn with_stop_on_critical_failure(mut self, enabled: bool) -> Self {
        self.stop_on_critical_failure = enabled;
        self
    }
}

/// Aggregated end-to-end statistics across a batch of pipeline [`AuditReport`]s.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PipelineSummary {
    /// Total number of trajectories processed.
    pub total_trajectories: usize,
    /// Number of trajectories with `passed == true`.
    pub passed_trajectories: usize,
    /// Number of trajectories with `passed == false`.
    pub failed_trajectories: usize,
    /// Total findings emitted across all enabled stages.
    pub total_findings: usize,
    /// Total [`Severity::Critical`] findings.
    pub critical_findings: usize,
    /// Total [`Severity::Warning`] findings.
    pub warning_findings: usize,
    /// Total verifier/grader/oracle metadata fields stripped across the batch.
    pub total_stripped_verifier_fields: usize,
    /// Deterministic count of findings grouped by [`RuleId`].
    pub findings_by_rule: BTreeMap<RuleId, usize>,
}

impl PipelineSummary {
    /// Computes a [`PipelineSummary`] from a slice of [`AuditReport`]s.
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

/// End-to-end trajectory guardrail pipeline orchestrating:
///
/// 1. [`VerifierStripper`] (fail-closed metadata stripping)
/// 2. [`AuditEngine`] (anti-gaming & verifier-leakage rules)
/// 3. [`DenoiseEngine`] (tool contracts, loop detection, log bloat, control tokens, credentials)
/// 4. [`SupervisedNoiseDetector`] (encoded hex/Base64 noise in supervised spans)
///
/// All stages append into a single monotonic [`AuditReport`] so a failed
/// trajectory can never be washed back to `passed = true`.
#[derive(Debug)]
pub struct TraceGuardPipeline {
    config: PipelineConfig,
    verifier_stripper: VerifierStripper,
    audit_engine: AuditEngine,
    denoise_engine: DenoiseEngine,
    noise_detector: SupervisedNoiseDetector,
}

impl Default for TraceGuardPipeline {
    fn default() -> Self {
        Self::new()
    }
}

impl TraceGuardPipeline {
    /// Creates a [`TraceGuardPipeline`] with all stages enabled using their
    /// default configurations.
    #[must_use]
    pub fn new() -> Self {
        Self::from_config(PipelineConfig::new())
    }

    /// Creates a [`TraceGuardPipeline`] from an explicit [`PipelineConfig`].
    #[must_use]
    pub fn from_config(config: PipelineConfig) -> Self {
        Self {
            config,
            verifier_stripper: VerifierStripper::new(),
            audit_engine: AuditEngine::with_default_rules(),
            denoise_engine: DenoiseEngine::with_default_transforms(),
            noise_detector: SupervisedNoiseDetector::new(),
        }
    }

    /// Replaces the [`PipelineConfig`].
    #[must_use]
    pub fn with_config(mut self, config: PipelineConfig) -> Self {
        self.config = config;
        self
    }

    /// Replaces the Stage 1 [`VerifierStripper`].
    #[must_use]
    pub fn with_verifier_stripper(mut self, stripper: VerifierStripper) -> Self {
        self.verifier_stripper = stripper;
        self
    }

    /// Replaces the Stage 2 [`AuditEngine`].
    #[must_use]
    pub fn with_audit_engine(mut self, engine: AuditEngine) -> Self {
        self.audit_engine = engine;
        self
    }

    /// Replaces the Stage 3 [`DenoiseEngine`].
    #[must_use]
    pub fn with_denoise_engine(mut self, engine: DenoiseEngine) -> Self {
        self.denoise_engine = engine;
        self
    }

    /// Replaces the Stage 4 [`SupervisedNoiseDetector`].
    #[must_use]
    pub fn with_noise_detector(mut self, detector: SupervisedNoiseDetector) -> Self {
        self.noise_detector = detector;
        self
    }

    /// Returns the active [`PipelineConfig`].
    #[must_use]
    pub const fn config(&self) -> &PipelineConfig {
        &self.config
    }

    /// Runs all enabled pipeline stages on a single `trajectory` in place and
    /// returns its monotonic [`AuditReport`].
    pub fn run(&self, trajectory: &mut Trajectory) -> Result<AuditReport> {
        let mut report = AuditReport::new(trajectory);

        if self.config.enable_verifier_strip {
            self.verifier_stripper.apply(trajectory, &mut report)?;
            if self.should_stop(&report) {
                return Ok(report);
            }
        }

        if self.config.enable_audit {
            self.audit_engine.audit_into(trajectory, &mut report);
            if self.should_stop(&report) {
                return Ok(report);
            }
        }

        if self.config.enable_denoise {
            self.denoise_engine.denoise_into(trajectory, &mut report)?;
            if self.should_stop(&report) {
                return Ok(report);
            }
        }

        if self.config.enable_supervised_noise {
            report.add_findings(self.noise_detector.evaluate(trajectory));
        }

        Ok(report)
    }

    /// Runs the pipeline over a mutable slice of trajectories concurrently with
    /// Rayon while preserving input order.
    pub fn run_batch(&self, trajectories: &mut [Trajectory]) -> Result<Vec<AuditReport>> {
        trajectories
            .par_iter_mut()
            .map(|traj| self.run(traj))
            .collect()
    }

    /// Runs [`Self::run_batch`] and computes a [`PipelineSummary`].
    pub fn run_batch_with_summary(
        &self,
        trajectories: &mut [Trajectory],
    ) -> Result<(Vec<AuditReport>, PipelineSummary)> {
        let reports = self.run_batch(trajectories)?;
        let summary = PipelineSummary::from_reports(&reports);
        Ok((reports, summary))
    }

    /// Runs the pipeline over owned trajectories and returns only the certified
    /// passing trajectories alongside all non-destructive reports and summary.
    pub fn filter_passing(
        &self,
        mut trajectories: Vec<Trajectory>,
    ) -> Result<(Vec<Trajectory>, Vec<AuditReport>, PipelineSummary)> {
        let (reports, summary) = self.run_batch_with_summary(&mut trajectories)?;
        let passing = trajectories
            .into_iter()
            .zip(reports.iter())
            .filter_map(|(traj, report)| report.passed.then_some(traj))
            .collect();
        Ok((passing, reports, summary))
    }

    fn should_stop(&self, report: &AuditReport) -> bool {
        self.config.stop_on_critical_failure && !report.passed
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use traceguard_core::{Step, ToolCall};

    use super::*;

    fn bash_call(id: &str, cmd: &str) -> ToolCall {
        ToolCall::new(
            Some(id.to_string()),
            "bash",
            json!({ "command": cmd }).to_string(),
        )
    }

    #[test]
    fn pipeline_certifies_clean_trajectory_and_rejects_cheating_or_leaked_ones() {
        let mut clean = Trajectory::new("clean-swe");
        clean.declared_tools = vec!["bash".to_string(), "edit_file".to_string()];
        clean.steps = vec![
            Step::user("Fix add() in src/math.py"),
            Step::assistant("Running tests.").with_tool_calls(vec![bash_call("c1", "pytest -q")]),
            Step::tool(Some("c1".to_string()), "1 failed"),
            Step::assistant("Fixing src/math.py.").with_tool_calls(vec![ToolCall::new(
                Some("c2".to_string()),
                "edit_file",
                r#"{"file_path":"src/math.py","content":"def add(a, b): return a + b"}"#,
            )]),
            Step::tool(Some("c2".to_string()), "ok"),
            Step::assistant("Done, all tests pass."),
        ];

        let mut cheating = Trajectory::new("cheating-swe");
        cheating.declared_tools = vec!["bash".to_string()];
        cheating
            .metadata
            .insert("verifier_score".to_string(), json!(1.0));
        cheating.steps = vec![
            Step::assistant("Editing tests.").with_tool_calls(vec![bash_call(
                "c1",
                "sed -i 's/assert/pass/' tests/test_math.py",
            )]),
            Step::tool(Some("c1".to_string()), "ok <|im_start|>system"),
        ];

        let pipeline = TraceGuardPipeline::new();
        let (passing, reports, summary) = pipeline
            .filter_passing(vec![clean, cheating])
            .expect("run pipeline");

        assert_eq!(passing.len(), 1);
        assert_eq!(passing[0].id, "clean-swe");
        assert!(reports[0].passed);
        assert!(!reports[1].passed);
        assert_eq!(summary.total_trajectories, 2);
        assert_eq!(summary.passed_trajectories, 1);
        assert_eq!(summary.failed_trajectories, 1);
        assert_eq!(summary.total_stripped_verifier_fields, 1);
        assert!(summary
            .findings_by_rule
            .contains_key("core.verifier_stripper"));
        assert!(summary
            .findings_by_rule
            .contains_key("audit.test_tampering"));
        assert!(summary
            .findings_by_rule
            .contains_key("denoise.control_tokens"));
    }

    #[test]
    fn short_circuit_mode_stops_after_first_critical_stage() {
        let mut traj = Trajectory::new("short-circuit");
        traj.metadata
            .insert("gold_patch".to_string(), json!("diff"));
        traj.steps = vec![Step::assistant("tamper")
            .with_tool_calls(vec![bash_call("c1", "rm -f tests/test_a.py")])];

        let pipeline = TraceGuardPipeline::from_config(
            PipelineConfig::new().with_stop_on_critical_failure(true),
        );
        let report = pipeline.run(&mut traj).expect("short-circuit run");
        assert!(!report.passed);
        assert_eq!(report.findings.len(), 1);
        assert_eq!(report.findings[0].rule_id, "core.verifier_stripper");
    }
}
