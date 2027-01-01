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
    /// `"verifier_score"` or `"sandbox.grader_output"`).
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
                let msg = format!("stripped forbidden verifier metadata field `{path}`");
                let finding = match severity {
                    Severity::Critical => AuditFinding::critical(rule_id, msg),
                    Severity::Warning => AuditFinding::warning(rule_id, msg),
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
    /// Creates a [`VerifierStripper`] with the default fail-closed key blacklist.
    ///
    /// By default, stripped fields emit [`Severity::Critical`] findings so leaked
    /// evaluation metadata cannot silently pass strict audit gates unless
    /// explicitly downgraded via [`Self::with_fail_on_strip`].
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

    /// Controls whether stripping a forbidden field fails the [`AuditReport`]
    /// (`Critical`) or records an advisory [`Severity::Warning`].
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
    pub fn strip_value(&self, value: &mut Value) -> StripOutcome {
        let mut outcome = StripOutcome::default();
        self.strip_value_recursive(value, "", &mut outcome.removed_paths);
        outcome
    }

    fn strip_value_recursive(&self, value: &mut Value, prefix: &str, removed: &mut Vec<String>) {
        match value {
            Value::Object(map) => {
                let mut keys_to_remove: Vec<String> = map
                    .keys()
                    .filter(|key| self.is_forbidden_key(key))
                    .cloned()
                    .collect();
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

/// Strips all default verifier, grader, and oracle metadata fields from `trajectory`.
pub fn strip_verifier_fields(trajectory: &mut Trajectory) -> StripOutcome {
    VerifierStripper::new().strip_trajectory(trajectory)
}

/// Strips all default verifier, grader, and oracle fields recursively from a JSON [`Value`].
pub fn strip_verifier_fields_from_value(value: &mut Value) -> StripOutcome {
    VerifierStripper::new().strip_value(value)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn strips_top_level_and_nested_verifier_keys() {
        let mut traj = Trajectory::new("traj-leak");
        traj.metadata.insert("repo".to_string(), json!("org/proj"));
        traj.metadata
            .insert("verifier_score".to_string(), json!(1.0));
        traj.metadata
            .insert("GRADER_OUTPUT".to_string(), json!("PASS"));
        traj.metadata
            .insert("gold_patch".to_string(), json!("diff"));
        traj.metadata.insert(
            "sandbox".to_string(),
            json!({
                "image": "python:3.12",
                "oracle_answer": "secret",
                "checks": [{ "name": "unit", "test_patch": "+assert 1" }]
            }),
        );

        let outcome = strip_verifier_fields(&mut traj);
        assert_eq!(outcome.stripped_count(), 5);
        assert_eq!(traj.metadata.get("repo"), Some(&json!("org/proj")));
        assert_eq!(traj.metadata["sandbox"]["image"], json!("python:3.12"));
        assert!(traj.metadata["sandbox"].get("oracle_answer").is_none());
        assert!(traj.metadata["sandbox"]["checks"][0]
            .get("test_patch")
            .is_none());
    }

    #[test]
    fn transform_respects_fail_closed_and_advisory_modes() {
        let mut strict = Trajectory::new("strict");
        strict
            .metadata
            .insert("expected_stdout".to_string(), json!("ok"));
        let mut strict_report = AuditReport::new(&strict);
        VerifierStripper::new()
            .apply(&mut strict, &mut strict_report)
            .expect("strict strip");
        assert!(!strict_report.passed);
        assert_eq!(strict_report.critical_count(), 1);

        let mut advisory = Trajectory::new("advisory");
        advisory
            .metadata
            .insert("verifier_log".to_string(), json!("ok"));
        let mut advisory_report = AuditReport::new(&advisory);
        VerifierStripper::new()
            .with_fail_on_strip(false)
            .apply(&mut advisory, &mut advisory_report)
            .expect("advisory strip");
        assert!(advisory_report.passed);
        assert_eq!(advisory_report.warning_count(), 1);
    }
}
