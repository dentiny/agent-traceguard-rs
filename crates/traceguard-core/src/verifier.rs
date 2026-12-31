//! Fail-closed stripping of verifier, grader, and oracle metadata fields.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::Result;
use crate::report::{AuditFinding, AuditReport, Severity};
use crate::traits::TrajectoryTransform;
use crate::trajectory::Trajectory;

/// Exact lowercase metadata keys treated as evaluation-side leakage.
const DEFAULT_FORBIDDEN_EXACT_KEYS: &[&str] = &[
    "verifier",
    "grader",
    "oracle",
    "gold_patch",
    "test_patch",
    "expected_stdout",
    "expected_stderr",
    "expected_output",
    "expected_answer",
    "expected_exit_code",
    "ground_truth",
    "reference_patch",
    "reference_solution",
    "solution_patch",
    "eval_patch",
    "hidden_tests",
];

/// Lowercase key prefixes treated as evaluation-side leakage.
const DEFAULT_FORBIDDEN_PREFIXES: &[&str] = &[
    "verifier_",
    "grader_",
    "oracle_",
    "gold_",
    "expected_",
    "test_patch_",
    "ground_truth_",
    "reference_patch_",
];

/// Summary of verifier/grader/oracle fields removed during stripping.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StripOutcome {
    /// Dot/bracket paths of all metadata keys removed (for example,
    /// `"verifier_score"` or `"nested.grader_output"`).
    pub removed_paths: Vec<String>,
}

impl StripOutcome {
    /// Returns the number of removed fields.
    #[must_use]
    pub fn stripped_count(&self) -> usize {
        self.removed_paths.len()
    }

    /// Returns `true` when no forbidden verifier fields were present.
    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.removed_paths.is_empty()
    }

    /// Converts removed field paths into structured [`AuditFinding`] entries.
    #[must_use]
    pub fn to_findings(&self, rule_id: &str, severity: Severity) -> Vec<AuditFinding> {
        self.removed_paths
            .iter()
            .map(|path| {
                let finding = match severity {
                    Severity::Critical => AuditFinding::critical(
                        rule_id,
                        format!("stripped forbidden verifier metadata field `{path}`"),
                    ),
                    Severity::Warning => AuditFinding::warning(
                        rule_id,
                        format!("stripped forbidden verifier metadata field `{path}`"),
                    ),
                };
                finding.with_evidence(path.clone())
            })
            .collect()
    }
}

/// Fail-closed sanitizer that recursively strips verifier, grader, and oracle
/// metadata keys from trajectories and raw JSON payloads.
#[derive(Debug, Clone)]
pub struct VerifierStripper {
    exact_keys: Vec<String>,
    prefixes: Vec<String>,
    fail_on_strip: bool,
}

impl Default for VerifierStripper {
    fn default() -> Self {
        Self::new()
    }
}

impl VerifierStripper {
    /// Creates a [`VerifierStripper`] with the default fail-closed verifier key
    /// blacklist.
    ///
    /// By default, stripped fields are recorded as [`Severity::Critical`]
    /// findings so leaked verifier metadata cannot silently pass strict audit
    /// gates unless explicitly downgraded via [`Self::with_fail_on_strip`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            exact_keys: DEFAULT_FORBIDDEN_EXACT_KEYS
                .iter()
                .map(|key| (*key).to_string())
                .collect(),
            prefixes: DEFAULT_FORBIDDEN_PREFIXES
                .iter()
                .map(|prefix| (*prefix).to_string())
                .collect(),
            fail_on_strip: true,
        }
    }

    /// Controls whether discovering and stripping a forbidden field marks the
    /// [`AuditReport`] as failed (`Critical`) or advisory (`Warning`).
    #[must_use]
    pub fn with_fail_on_strip(mut self, fail_on_strip: bool) -> Self {
        self.fail_on_strip = fail_on_strip;
        self
    }

    /// Appends an additional case-insensitive exact key to strip.
    #[must_use]
    pub fn with_extra_exact_key(mut self, key: impl Into<String>) -> Self {
        self.exact_keys.push(key.into().to_ascii_lowercase());
        self
    }

    /// Appends an additional case-insensitive key prefix to strip.
    #[must_use]
    pub fn with_extra_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.prefixes.push(prefix.into().to_ascii_lowercase());
        self
    }

    /// Returns `true` if `key` matches any forbidden exact key or prefix
    /// (ASCII case-insensitive).
    #[must_use]
    pub fn is_forbidden_key(&self, key: &str) -> bool {
        let lowered = key.to_ascii_lowercase();
        self.exact_keys.iter().any(|exact| exact == &lowered)
            || self
                .prefixes
                .iter()
                .any(|prefix| lowered.starts_with(prefix.as_str()))
    }

    /// Recursively removes all forbidden keys from `trajectory.metadata`.
    pub fn strip_trajectory(&self, trajectory: &mut Trajectory) -> StripOutcome {
        let mut outcome = StripOutcome::default();
        let keys_to_remove: Vec<String> = trajectory
            .metadata
            .keys()
            .filter(|key| self.is_forbidden_key(key))
            .cloned()
            .collect();

        for key in keys_to_remove {
            trajectory.metadata.remove(&key);
            outcome.removed_paths.push(key);
        }

        for (key, value) in &mut trajectory.metadata {
            self.strip_value_recursive(value, key, &mut outcome.removed_paths);
        }

        outcome
    }

    /// Recursively removes all forbidden keys from an arbitrary JSON [`Value`].
    ///
    /// This is useful when ingesting raw JSONL trajectory records before
    /// deserializing them into [`Trajectory`].
    pub fn strip_value(&self, value: &mut Value) -> StripOutcome {
        let mut outcome = StripOutcome::default();
        self.strip_value_recursive(value, "", &mut outcome.removed_paths);
        outcome
    }

    fn strip_value_recursive(&self, value: &mut Value, prefix: &str, removed: &mut Vec<String>) {
        match value {
            Value::Object(map) => {
                let mut keys_to_remove = Vec::new();
                for key in map.keys() {
                    if self.is_forbidden_key(key) {
                        keys_to_remove.push(key.clone());
                    }
                }
                keys_to_remove.sort();
                for key in keys_to_remove {
                    map.remove(&key);
                    let path = if prefix.is_empty() {
                        key
                    } else {
                        format!("{prefix}.{key}")
                    };
                    removed.push(path);
                }

                let mut remaining_keys: Vec<String> = map.keys().cloned().collect();
                remaining_keys.sort();
                for key in remaining_keys {
                    if let Some(child) = map.get_mut(&key) {
                        let next_prefix = if prefix.is_empty() {
                            key
                        } else {
                            format!("{prefix}.{key}")
                        };
                        self.strip_value_recursive(child, &next_prefix, removed);
                    }
                }
            }
            Value::Array(items) => {
                for (idx, item) in items.iter_mut().enumerate() {
                    let next_prefix = format!("{prefix}[{idx}]");
                    self.strip_value_recursive(item, &next_prefix, removed);
                }
            }
            Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => {}
        }
    }
}

impl TrajectoryTransform for VerifierStripper {
    fn transform_id(&self) -> &'static str {
        "core.verifier_stripper"
    }

    fn description(&self) -> &'static str {
        "Fail-closed recursive removal of verifier, grader, and oracle metadata keys."
    }

    fn apply(&self, trajectory: &mut Trajectory, report: &mut AuditReport) -> Result<()> {
        let outcome = self.strip_trajectory(trajectory);
        if !outcome.is_clean() {
            report.metrics.stripped_verifier_fields += outcome.stripped_count();
            let severity = if self.fail_on_strip {
                Severity::Critical
            } else {
                Severity::Warning
            };
            report.add_findings(outcome.to_findings(self.transform_id(), severity));
        }
        Ok(())
    }
}

/// Convenience helper that strips all default verifier, grader, and oracle
/// metadata fields from `trajectory` using [`VerifierStripper::new`].
pub fn strip_verifier_fields(trajectory: &mut Trajectory) -> StripOutcome {
    VerifierStripper::new().strip_trajectory(trajectory)
}

/// Convenience helper that strips all default verifier, grader, and oracle
/// fields recursively from a raw JSON [`Value`].
pub fn strip_verifier_fields_from_value(value: &mut Value) -> StripOutcome {
    VerifierStripper::new().strip_value(value)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn strips_top_level_and_nested_verifier_keys_case_insensitively() {
        let mut traj = Trajectory::new("traj-leak");
        traj.metadata
            .insert("repo".to_string(), json!("org/project"));
        traj.metadata
            .insert("verifier_score".to_string(), json!(1.0));
        traj.metadata
            .insert("GRADER_OUTPUT".to_string(), json!("PASS"));
        traj.metadata
            .insert("gold_patch".to_string(), json!("diff --git ..."));
        traj.metadata
            .insert("expected_stdout".to_string(), json!("42\n"));
        traj.metadata
            .insert("test_patch".to_string(), json!("+assert add(1, 1) == 2"));
        traj.metadata.insert(
            "sandbox".to_string(),
            json!({
                "image": "python:3.12",
                "oracle_answer": "secret",
                "checks": [
                    { "name": "unit", "verifier_log": "ok" }
                ]
            }),
        );

        let outcome = strip_verifier_fields(&mut traj);
        assert!(!outcome.is_clean());
        assert_eq!(outcome.stripped_count(), 7);
        assert!(outcome
            .removed_paths
            .contains(&"verifier_score".to_string()));
        assert!(outcome.removed_paths.contains(&"GRADER_OUTPUT".to_string()));
        assert!(outcome.removed_paths.contains(&"gold_patch".to_string()));
        assert!(outcome
            .removed_paths
            .contains(&"expected_stdout".to_string()));
        assert!(outcome.removed_paths.contains(&"test_patch".to_string()));
        assert!(outcome
            .removed_paths
            .contains(&"sandbox.oracle_answer".to_string()));
        assert!(outcome
            .removed_paths
            .contains(&"sandbox.checks[0].verifier_log".to_string()));

        // Benign metadata remains intact.
        assert_eq!(traj.metadata.get("repo"), Some(&json!("org/project")));
        assert_eq!(traj.metadata["sandbox"]["image"], json!("python:3.12"));
        assert_eq!(traj.metadata["sandbox"]["checks"][0]["name"], json!("unit"));
    }

    #[test]
    fn clean_trajectory_passes_unchanged() {
        let mut traj = Trajectory::new("traj-clean");
        traj.metadata.insert("language".to_string(), json!("rust"));
        traj.metadata
            .insert("task_id".to_string(), json!("swe-123"));

        let mut report = AuditReport::new(&traj);
        VerifierStripper::new()
            .apply(&mut traj, &mut report)
            .expect("apply stripper");

        assert!(report.passed);
        assert!(report.findings.is_empty());
        assert_eq!(report.metrics.stripped_verifier_fields, 0);
        assert_eq!(traj.metadata.len(), 2);
    }

    #[test]
    fn transform_fail_closed_vs_advisory_mode() {
        let mut traj_strict = Trajectory::new("traj-strict");
        traj_strict
            .metadata
            .insert("oracle_hint".to_string(), json!("use binary search"));
        let mut report_strict = AuditReport::new(&traj_strict);
        VerifierStripper::new()
            .apply(&mut traj_strict, &mut report_strict)
            .expect("apply strict");
        assert!(!report_strict.passed);
        assert_eq!(report_strict.critical_count(), 1);
        assert_eq!(report_strict.metrics.stripped_verifier_fields, 1);

        let mut traj_warn = Trajectory::new("traj-warn");
        traj_warn
            .metadata
            .insert("verifier_exit_code".to_string(), json!(0));
        let mut report_warn = AuditReport::new(&traj_warn);
        VerifierStripper::new()
            .with_fail_on_strip(false)
            .apply(&mut traj_warn, &mut report_warn)
            .expect("apply advisory");
        assert!(report_warn.passed);
        assert_eq!(report_warn.warning_count(), 1);
        assert_eq!(report_warn.metrics.stripped_verifier_fields, 1);
    }

    #[test]
    fn strips_raw_json_value_and_custom_keys() {
        let mut raw = json!({
            "id": "raw-1",
            "verifier_passed": true,
            "custom_secret_flag": "leak",
            "steps": []
        });

        let stripper = VerifierStripper::new().with_extra_exact_key("custom_secret_flag");
        let outcome = stripper.strip_value(&mut raw);
        assert_eq!(outcome.stripped_count(), 2);
        assert!(raw.get("verifier_passed").is_none());
        assert!(raw.get("custom_secret_flag").is_none());
        assert_eq!(raw["id"], json!("raw-1"));

        let mut raw2 = json!({ "gold_patch": "abc", "ok": 1 });
        let outcome2 = strip_verifier_fields_from_value(&mut raw2);
        assert_eq!(outcome2.removed_paths, vec!["gold_patch".to_string()]);
        assert_eq!(raw2["ok"], json!(1));
    }
}
