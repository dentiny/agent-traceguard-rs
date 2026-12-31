//! Core extensible traits for auditing and transforming agent trajectories.

use crate::error::Result;
use crate::report::{AuditFinding, AuditReport};
use crate::trajectory::Trajectory;

/// Read-only audit rule evaluated over a [`Trajectory`].
///
/// Implementations must be thread-safe (`Send + Sync`) so rule suites can be
/// evaluated concurrently across trajectories with Rayon.
pub trait AuditRule: Send + Sync {
    /// Returns the stable, machine-readable identifier of this rule
    /// (for example, `"audit.test_tampering"`).
    fn rule_id(&self) -> &'static str;

    /// Returns a concise human-readable description of what this rule detects.
    fn description(&self) -> &'static str;

    /// Evaluates the rule against `trajectory` and returns all findings.
    ///
    /// Returning an empty [`Vec`] indicates no violations were detected.
    fn evaluate(&self, trajectory: &Trajectory) -> Vec<AuditFinding>;
}

/// Non-destructive or sanitizing transform applied to a [`Trajectory`] alongside
/// its [`AuditReport`].
///
/// Transforms may sanitize fields (such as stripping leaked verifier metadata or
/// truncating bloated tool logs) and record corresponding findings on `report`,
/// while strictly preserving [`AuditReport`]'s monotonic failure invariant.
pub trait TrajectoryTransform: Send + Sync {
    /// Returns the stable, machine-readable identifier of this transform
    /// (for example, `"core.verifier_stripper"`).
    fn transform_id(&self) -> &'static str;

    /// Returns a concise human-readable description of this transform.
    fn description(&self) -> &'static str;

    /// Applies the transform in place and records any findings or metrics on `report`.
    fn apply(&self, trajectory: &mut Trajectory, report: &mut AuditReport) -> Result<()>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::report::Severity;
    use crate::trajectory::Step;

    struct EmptyTrajectoryRule;

    impl AuditRule for EmptyTrajectoryRule {
        fn rule_id(&self) -> &'static str {
            "test.empty_trajectory"
        }

        fn description(&self) -> &'static str {
            "Flags trajectories with zero steps."
        }

        fn evaluate(&self, trajectory: &Trajectory) -> Vec<AuditFinding> {
            if trajectory.steps.is_empty() {
                vec![AuditFinding::critical(
                    self.rule_id(),
                    "trajectory has no steps",
                )]
            } else {
                Vec::new()
            }
        }
    }

    struct TrimContentTransform;

    impl TrajectoryTransform for TrimContentTransform {
        fn transform_id(&self) -> &'static str {
            "test.trim_content"
        }

        fn description(&self) -> &'static str {
            "Trims surrounding whitespace from step content."
        }

        fn apply(&self, trajectory: &mut Trajectory, report: &mut AuditReport) -> Result<()> {
            for (idx, step) in trajectory.steps.iter_mut().enumerate() {
                let trimmed = step.content.trim().to_string();
                if trimmed.len() != step.content.len() {
                    step.content = trimmed;
                    report.add_finding(
                        AuditFinding::warning(self.transform_id(), "trimmed step content")
                            .with_step(idx),
                    );
                }
            }
            Ok(())
        }
    }

    #[test]
    fn traits_are_object_safe_and_send_sync() {
        let rule: Box<dyn AuditRule> = Box::new(EmptyTrajectoryRule);
        let transform: Box<dyn TrajectoryTransform> = Box::new(TrimContentTransform);

        let mut traj = Trajectory::new("trait-check");
        let findings = rule.evaluate(&traj);
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].severity, Severity::Critical);

        traj.steps.push(Step::user("  hello  "));
        let mut report = AuditReport::new(&traj);
        transform
            .apply(&mut traj, &mut report)
            .expect("apply transform");
        assert_eq!(traj.steps[0].content, "hello");
        assert!(report.passed);
        assert_eq!(report.warning_count(), 1);
    }
}
