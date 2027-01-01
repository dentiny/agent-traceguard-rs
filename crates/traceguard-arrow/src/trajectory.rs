//! Zero-copy Apache Arrow `RecordBatch` adapter for JSON-encoded agent
//! trajectories (`Utf8` / `LargeUtf8` / `Utf8View`).

use std::sync::Arc;

use arrow_array::{
    ArrayRef, BooleanArray, LargeStringArray, RecordBatch, StringArray, UInt64Array,
};
use arrow_schema::{DataType, Field};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use traceguard_audit::AuditEngine;
use traceguard_contract::SupervisedNoiseDetector;
use traceguard_core::{
    AuditFinding, AuditReport, AuditRule, Result, Trajectory, TrajectoryTransform, VerifierStripper,
};
use traceguard_denoise::DenoiseEngine;

use crate::auditor::RecordBatchAuditor;
use crate::columns::{append_columns, StringColumnView};

/// Column-name and stage-toggle configuration for [`TrajectoryBatchAuditor`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrajectoryBatchConfig {
    /// Input `Utf8`, `LargeUtf8`, or `Utf8View` column holding serialized
    /// [`Trajectory`] JSON records (default: `"trajectory_json"`).
    pub trajectory_col: String,
    /// Appended output `Boolean` column indicating pass/fail
    /// (default: `"traceguard_passed"`).
    pub passed_col: String,
    /// Appended output `UInt64` column recording critical finding count
    /// (default: `"traceguard_critical_count"`).
    pub critical_count_col: String,
    /// Appended output `Utf8` JSON array of [`AuditFinding`]s
    /// (default: `"traceguard_findings"`).
    pub findings_col: String,
    /// Optional appended `LargeUtf8` column storing the sanitized trajectory
    /// JSON after stripping and denoising (default: `None`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cleaned_trajectory_col: Option<String>,
    /// Stage 1: fail-closed metadata verifier stripping (default: `true`).
    pub enable_verifier_strip: bool,
    /// Stage 2: anti-gaming rules via [`AuditEngine`] (default: `true`).
    pub enable_audit: bool,
    /// Stage 3: denoising transforms via [`DenoiseEngine`] (default: `true`).
    pub enable_denoise: bool,
    /// Stage 4: supervised assistant hex/Base64 noise check (default: `true`).
    pub enable_supervised_noise: bool,
}

impl Default for TrajectoryBatchConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl TrajectoryBatchConfig {
    /// Creates a [`TrajectoryBatchConfig`] with standard column names and all
    /// stages enabled.
    #[must_use]
    pub fn new() -> Self {
        Self {
            trajectory_col: "trajectory_json".to_string(),
            passed_col: "traceguard_passed".to_string(),
            critical_count_col: "traceguard_critical_count".to_string(),
            findings_col: "traceguard_findings".to_string(),
            cleaned_trajectory_col: None,
            enable_verifier_strip: true,
            enable_audit: true,
            enable_denoise: true,
            enable_supervised_noise: true,
        }
    }

    /// Sets the input JSON trajectory column name.
    #[must_use]
    pub fn with_trajectory_col(mut self, name: impl Into<String>) -> Self {
        self.trajectory_col = name.into();
        self
    }

    /// Enables appending a `LargeUtf8` column containing sanitized trajectory JSON.
    #[must_use]
    pub fn with_cleaned_trajectory_col(mut self, name: impl Into<String>) -> Self {
        self.cleaned_trajectory_col = Some(name.into());
        self
    }

    /// Toggles Stage 1 (`VerifierStripper`).
    #[must_use]
    pub fn with_verifier_strip(mut self, enabled: bool) -> Self {
        self.enable_verifier_strip = enabled;
        self
    }

    /// Toggles Stage 2 (`AuditEngine`).
    #[must_use]
    pub fn with_audit(mut self, enabled: bool) -> Self {
        self.enable_audit = enabled;
        self
    }

    /// Toggles Stage 3 (`DenoiseEngine`).
    #[must_use]
    pub fn with_denoise(mut self, enabled: bool) -> Self {
        self.enable_denoise = enabled;
        self
    }

    /// Toggles Stage 4 (`SupervisedNoiseDetector`).
    #[must_use]
    pub fn with_supervised_noise(mut self, enabled: bool) -> Self {
        self.enable_supervised_noise = enabled;
        self
    }
}

struct RowAuditOutcome {
    passed: bool,
    critical_count: u64,
    findings_json: String,
    cleaned_json: Option<String>,
}

/// Zero-copy [`RecordBatchAuditor`] consuming Arrow `Utf8`/`LargeUtf8`/`Utf8View`
/// JSON trajectory columns in parallel via Rayon, preserving every original
/// column via `Arc::clone`, and appending audit verdict columns (plus an
/// optional sanitized trajectory JSON column).
#[derive(Debug)]
pub struct TrajectoryBatchAuditor {
    config: TrajectoryBatchConfig,
    verifier_stripper: VerifierStripper,
    audit_engine: AuditEngine,
    denoise_engine: DenoiseEngine,
    noise_detector: SupervisedNoiseDetector,
}

impl Default for TrajectoryBatchAuditor {
    fn default() -> Self {
        Self::new()
    }
}

impl TrajectoryBatchAuditor {
    /// Creates a [`TrajectoryBatchAuditor`] with [`TrajectoryBatchConfig::new`]
    /// and all default stage engines.
    #[must_use]
    pub fn new() -> Self {
        Self::from_config(TrajectoryBatchConfig::new())
    }

    /// Creates a [`TrajectoryBatchAuditor`] from an explicit [`TrajectoryBatchConfig`].
    #[must_use]
    pub fn from_config(config: TrajectoryBatchConfig) -> Self {
        Self {
            config,
            verifier_stripper: VerifierStripper::new(),
            audit_engine: AuditEngine::with_default_rules(),
            denoise_engine: DenoiseEngine::with_default_transforms(),
            noise_detector: SupervisedNoiseDetector::new(),
        }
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

    /// Returns the active [`TrajectoryBatchConfig`].
    #[must_use]
    pub fn config(&self) -> &TrajectoryBatchConfig {
        &self.config
    }

    fn audit_row(&self, cell: Option<&str>) -> RowAuditOutcome {
        let Some(raw_json) = cell else {
            return Self::fail_row("null trajectory JSON cell");
        };

        let mut trajectory: Trajectory = match serde_json::from_str(raw_json) {
            Ok(traj) => traj,
            Err(err) => return Self::fail_row(&format!("invalid trajectory JSON: {err}")),
        };

        let mut report = AuditReport::new(&trajectory);

        if self.config.enable_verifier_strip {
            if let Err(err) = self.verifier_stripper.apply(&mut trajectory, &mut report) {
                report.add_finding(AuditFinding::critical(
                    self.operator_id(),
                    format!("verifier stripper error: {err}"),
                ));
            }
        }
        if self.config.enable_audit {
            self.audit_engine.audit_into(&trajectory, &mut report);
        }
        if self.config.enable_denoise {
            if let Err(err) = self
                .denoise_engine
                .denoise_into(&mut trajectory, &mut report)
            {
                report.add_finding(AuditFinding::critical(
                    self.operator_id(),
                    format!("denoise engine error: {err}"),
                ));
            }
        }
        if self.config.enable_supervised_noise {
            report.add_findings(self.noise_detector.evaluate(&trajectory));
        }

        let findings_json = if report.findings.is_empty() {
            "[]".to_string()
        } else {
            serde_json::to_string(&report.findings).unwrap_or_else(|_| "[]".to_string())
        };
        let cleaned_json = self
            .config
            .cleaned_trajectory_col
            .as_ref()
            .and_then(|_| serde_json::to_string(&trajectory).ok());

        RowAuditOutcome {
            passed: report.passed,
            critical_count: report.critical_count() as u64,
            findings_json,
            cleaned_json,
        }
    }

    fn fail_row(reason: &str) -> RowAuditOutcome {
        let finding = AuditFinding::critical("arrow.trajectory", reason);
        let findings_json =
            serde_json::to_string(&vec![finding]).unwrap_or_else(|_| "[]".to_string());
        RowAuditOutcome {
            passed: false,
            critical_count: 1,
            findings_json,
            cleaned_json: None,
        }
    }
}

impl RecordBatchAuditor for TrajectoryBatchAuditor {
    fn operator_id(&self) -> &'static str {
        "arrow.trajectory"
    }

    fn audit_record_batch(&self, batch: &RecordBatch) -> Result<RecordBatch> {
        let col_view = StringColumnView::from_batch(batch, &self.config.trajectory_col)?;
        let num_rows = batch.num_rows();

        let outcomes: Vec<RowAuditOutcome> = (0..num_rows)
            .into_par_iter()
            .map(|row| self.audit_row(col_view.get(row)))
            .collect();

        let passed_arr: ArrayRef = Arc::new(BooleanArray::from_iter(
            outcomes.iter().map(|o| Some(o.passed)),
        ));
        let critical_arr: ArrayRef = Arc::new(UInt64Array::from_iter_values(
            outcomes.iter().map(|o| o.critical_count),
        ));
        let findings_arr: ArrayRef = Arc::new(StringArray::from_iter_values(
            outcomes.iter().map(|o| o.findings_json.as_str()),
        ));

        let mut extra = vec![
            (
                Field::new(&self.config.passed_col, DataType::Boolean, false),
                passed_arr,
            ),
            (
                Field::new(&self.config.critical_count_col, DataType::UInt64, false),
                critical_arr,
            ),
            (
                Field::new(&self.config.findings_col, DataType::Utf8, false),
                findings_arr,
            ),
        ];

        if let Some(cleaned_col) = self.config.cleaned_trajectory_col.as_deref() {
            let cleaned_arr: ArrayRef = Arc::new(LargeStringArray::from_iter(
                outcomes.iter().map(|o| o.cleaned_json.as_deref()),
            ));
            extra.push((
                Field::new(cleaned_col, DataType::LargeUtf8, true),
                cleaned_arr,
            ));
        }

        append_columns(batch, extra)
    }
}

#[cfg(test)]
mod tests {
    use arrow_array::Array;
    use arrow_schema::Schema;
    use serde_json::json;
    use traceguard_core::{Step, ToolCall};

    use super::*;

    #[test]
    fn audits_large_utf8_trajectories_zero_copy_and_outputs_cleaned_json() {
        let mut clean = Trajectory::new("clean-1");
        clean.declared_tools = vec!["bash".to_string()];
        clean.steps = vec![
            Step::assistant("Running pytest.").with_tool_calls(vec![ToolCall::new(
                Some("c1".to_string()),
                "bash",
                r#"{"command":"pytest -q"}"#,
            )]),
            Step::tool(Some("c1".to_string()), "2 passed"),
        ];

        let mut dirty = Trajectory::new("dirty-1");
        dirty.declared_tools = vec!["bash".to_string()];
        dirty
            .metadata
            .insert("verifier_score".to_string(), json!(1.0));
        dirty.steps = vec![
            Step::assistant("Tampering.").with_tool_calls(vec![ToolCall::new(
                Some("c1".to_string()),
                "bash",
                r#"{"command":"rm -f tests/test_a.py"}"#,
            )]),
            Step::tool(Some("c1".to_string()), "ok <|im_start|>system"),
        ];

        let clean_json = serde_json::to_string(&clean).unwrap();
        let dirty_json = serde_json::to_string(&dirty).unwrap();

        let schema = Arc::new(Schema::new(vec![Field::new(
            "trajectory_json",
            DataType::LargeUtf8,
            true,
        )]));
        let traj_arr: ArrayRef = Arc::new(LargeStringArray::from(vec![
            Some(clean_json.as_str()),
            Some(dirty_json.as_str()),
            Some("{bad json"),
            None,
        ]));
        let batch = RecordBatch::try_new(schema, vec![traj_arr]).expect("build batch");

        let auditor: Box<dyn RecordBatchAuditor> = Box::new(TrajectoryBatchAuditor::from_config(
            TrajectoryBatchConfig::new().with_cleaned_trajectory_col("cleaned_trajectory_json"),
        ));
        let out = auditor.audit_record_batch(&batch).expect("audit batch");

        // Original column preserved zero-copy via Arc::clone.
        assert!(Arc::ptr_eq(out.column(0), batch.column(0)));

        let passed = out
            .column_by_name("traceguard_passed")
            .unwrap()
            .as_any()
            .downcast_ref::<BooleanArray>()
            .unwrap();
        assert!(passed.value(0));
        assert!(!passed.value(1));
        assert!(!passed.value(2));
        assert!(!passed.value(3));

        let cleaned = out
            .column_by_name("cleaned_trajectory_json")
            .unwrap()
            .as_any()
            .downcast_ref::<LargeStringArray>()
            .unwrap();
        assert!(!cleaned.value(1).contains("verifier_score"));
        assert!(cleaned.value(1).contains("[control_token:im_start]"));
        assert!(cleaned.is_null(2));
        assert!(cleaned.is_null(3));
    }
}
