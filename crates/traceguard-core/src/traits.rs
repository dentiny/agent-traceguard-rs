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

/// Adapter wrapping any read-only [`AuditRule`] as a [`TrajectoryTransform`]
/// so rules and sanitizers can compose in the same transform pipeline.
#[derive(Debug, Clone)]
pub struct RuleTransform<R>(pub R);

impl<R: AuditRule> RuleTransform<R> {
    /// Wraps `rule` as a [`TrajectoryTransform`].
    #[must_use]
    pub const fn new(rule: R) -> Self {
        Self(rule)
    }
}

impl<R: AuditRule> TrajectoryTransform for RuleTransform<R> {
    fn transform_id(&self) -> &'static str {
        self.0.rule_id()
    }

    fn description(&self) -> &'static str {
        self.0.description()
    }

    fn apply(&self, trajectory: &mut Trajectory, report: &mut AuditReport) -> Result<()> {
        report.add_findings(self.0.evaluate(trajectory));
        Ok(())
    }
}
