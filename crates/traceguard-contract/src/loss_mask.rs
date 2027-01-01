//! High-throughput, zero-copy validation of tokenized `(role_mask, loss_mask)`
//! supervision contracts.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use traceguard_core::{AuditFinding, Role};

/// Stable rule identifier emitted when converting [`LossMaskReport`] violations
/// into [`AuditFinding`]s.
pub const LOSS_MASK_RULE_ID: &str = "contract.loss_mask";

/// Serializable policy controlling [`LossMaskContract`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LossMaskConfig {
    /// For complete (non-split) samples (`is_split == false`), require the final
    /// EOS token to be supervised (`loss_mask[last] == 1`) (default: `true`).
    pub require_eos_unmasked: bool,
    /// For split intermediate chunks (`is_split == true`), allow the final
    /// non-terminal EOD token to be supervised (`loss_mask[last] == 1`). When
    /// `false` (default), `loss_mask[last]` must be `0`.
    pub train_split_eod: bool,
    /// Minimum number of supervised (`loss_mask == 1`) tokens required in a
    /// valid sample (default: `1`).
    pub min_supervised_tokens: usize,
}

impl Default for LossMaskConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl LossMaskConfig {
    /// Creates a [`LossMaskConfig`] with recommended SFT/RFT defaults.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            require_eos_unmasked: true,
            train_split_eod: false,
            min_supervised_tokens: 1,
        }
    }

    /// Sets whether non-split samples must keep their final EOS token unmasked.
    #[must_use]
    pub const fn with_require_eos_unmasked(mut self, required: bool) -> Self {
        self.require_eos_unmasked = required;
        self
    }

    /// Sets whether split chunks are allowed to train on their trailing EOD token.
    #[must_use]
    pub const fn with_train_split_eod(mut self, allowed: bool) -> Self {
        self.train_split_eod = allowed;
        self
    }

    /// Sets the minimum required supervised token count.
    #[must_use]
    pub const fn with_min_supervised_tokens(mut self, min_tokens: usize) -> Self {
        self.min_supervised_tokens = min_tokens;
        self
    }
}

/// Specific supervision contract violation detected by [`LossMaskContract`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LossMaskViolation {
    /// Input `role_mask` or `loss_mask` was empty.
    EmptySequence,
    /// `role_mask.len()` did not equal `loss_mask.len()`.
    LengthMismatch {
        /// Length of `role_mask`.
        role_len: usize,
        /// Length of `loss_mask`.
        loss_len: usize,
    },
    /// `loss_mask` contained a byte outside `{0, 1}`.
    NonBinaryLossValue {
        /// Index of the first non-binary byte.
        first_token_idx: usize,
        /// Observed invalid byte value.
        value: u8,
    },
    /// `role_mask` contained a byte outside `{0, 1, 2, 3}` (`System..=Tool`).
    InvalidRoleCode {
        /// Index of the first invalid role byte.
        first_token_idx: usize,
        /// Observed invalid byte value.
        value: u8,
    },
    /// Supervised token count was below `min_supervised_tokens`.
    InsufficientSupervisedTokens {
        /// Observed count of `loss_mask == 1` tokens.
        loss_tokens: usize,
        /// Configured minimum required count.
        min_required: usize,
    },
    /// A non-assistant role (`System`, `User`, or `Tool`) had `loss_mask == 1`.
    PromptOrToolLeakage {
        /// Non-assistant role that leaked into the loss mask.
        role: Role,
        /// Index of the first leaked token for this role.
        first_token_idx: usize,
        /// Total number of leaked tokens for this role.
        leaked_tokens: usize,
    },
    /// Complete sample (`is_split == false`) masked its terminal EOS token (`loss_mask[last] == 0`).
    EosMasked {
        /// Index of the terminal token (`len - 1`).
        last_token_idx: usize,
    },
    /// Split chunk (`is_split == true`) unmasked its non-terminal trailing EOD
    /// while `train_split_eod == false`.
    SplitEodUnmasked {
        /// Index of the terminal token (`len - 1`).
        last_token_idx: usize,
    },
}

/// Validation result and supervision density metrics for a single tokenized sample.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LossMaskReport {
    /// `true` iff `errors` is empty.
    pub passed: bool,
    /// Total token length of the sample.
    pub total_tokens: usize,
    /// Count of tokens with `loss_mask == 1`.
    pub loss_tokens: usize,
    /// Fraction `loss_tokens / total_tokens` (`0.0` for empty inputs).
    pub loss_density: f64,
    /// All contract violations detected on this sample.
    pub errors: Vec<LossMaskViolation>,
}

impl LossMaskReport {
    /// Converts all recorded [`LossMaskViolation`]s into [`AuditFinding`]s so
    /// token-level contract checks compose seamlessly with `AuditReport`.
    #[must_use]
    pub fn to_findings(&self) -> Vec<AuditFinding> {
        self.errors
            .iter()
            .map(|err| {
                AuditFinding::critical(LOSS_MASK_RULE_ID, format!("{err:?}")).with_evidence(
                    format!(
                        "loss_tokens={}/{}, density={:.4}",
                        self.loss_tokens, self.total_tokens, self.loss_density
                    ),
                )
            })
            .collect()
    }
}

/// Zero-copy borrowed view of one tokenized sample for batch validation.
#[derive(Debug, Clone, Copy)]
pub struct LossMaskSample<'a> {
    /// Per-token role byte codes (`0=System, 1=User, 2=Assistant, 3=Tool`).
    pub role_mask: &'a [u8],
    /// Per-token binary loss mask (`0` or `1`).
    pub loss_mask: &'a [u8],
    /// `true` when this slice is an intermediate chunk split from a longer rollout.
    pub is_split: bool,
}

impl<'a> LossMaskSample<'a> {
    /// Creates a borrowed [`LossMaskSample`].
    #[must_use]
    pub const fn new(role_mask: &'a [u8], loss_mask: &'a [u8], is_split: bool) -> Self {
        Self {
            role_mask,
            loss_mask,
            is_split,
        }
    }
}

/// Zero-copy, branch-light token-level loss-mask contract validator.
///
/// The hot path performs a single branchless pass over `(role_mask, loss_mask)`
/// slices so valid samples incur zero heap allocations and auto-vectorize cleanly.
#[derive(Debug, Clone, Copy, Default)]
pub struct LossMaskContract {
    config: LossMaskConfig,
}

impl LossMaskContract {
    /// Creates a [`LossMaskContract`] with [`LossMaskConfig::new`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            config: LossMaskConfig::new(),
        }
    }

    /// Creates a [`LossMaskContract`] from an explicit [`LossMaskConfig`].
    #[must_use]
    pub const fn from_config(config: LossMaskConfig) -> Self {
        Self { config }
    }

    /// Returns the active [`LossMaskConfig`].
    #[must_use]
    pub const fn config(&self) -> &LossMaskConfig {
        &self.config
    }

    /// Validates a single tokenized `(role_mask, loss_mask)` pair without copying.
    #[must_use]
    pub fn validate(&self, role_mask: &[u8], loss_mask: &[u8], is_split: bool) -> LossMaskReport {
        if role_mask.len() != loss_mask.len() {
            return LossMaskReport {
                passed: false,
                total_tokens: role_mask.len().max(loss_mask.len()),
                loss_tokens: 0,
                loss_density: 0.0,
                errors: vec![LossMaskViolation::LengthMismatch {
                    role_len: role_mask.len(),
                    loss_len: loss_mask.len(),
                }],
            };
        }

        let len = loss_mask.len();
        if len == 0 {
            return LossMaskReport {
                passed: false,
                total_tokens: 0,
                loss_tokens: 0,
                loss_density: 0.0,
                errors: vec![LossMaskViolation::EmptySequence],
            };
        }

        // Branch-light single-pass scan (auto-vectorizes on release builds).
        let assistant_code = Role::Assistant.as_u8();
        let mut bad_loss: u8 = 0;
        let mut bad_role: u8 = 0;
        let mut leak_count: usize = 0;
        let mut loss_tokens: usize = 0;

        for (&role, &loss) in role_mask.iter().zip(loss_mask.iter()) {
            bad_loss |= loss & !1u8;
            bad_role |= role & !3u8;
            let is_one = usize::from(loss == 1);
            loss_tokens += is_one;
            leak_count += usize::from((loss == 1) & (role != assistant_code));
        }

        let mut errors = Vec::new();
        if bad_loss != 0 {
            if let Some((idx, &val)) = loss_mask.iter().enumerate().find(|(_, &v)| v > 1) {
                errors.push(LossMaskViolation::NonBinaryLossValue {
                    first_token_idx: idx,
                    value: val,
                });
            }
        }
        if bad_role != 0 {
            if let Some((idx, &val)) = role_mask.iter().enumerate().find(|(_, &v)| v > 3) {
                errors.push(LossMaskViolation::InvalidRoleCode {
                    first_token_idx: idx,
                    value: val,
                });
            }
        }
        if leak_count > 0 {
            Self::collect_role_leakage(role_mask, loss_mask, &mut errors);
        }

        if loss_tokens < self.config.min_supervised_tokens {
            errors.push(LossMaskViolation::InsufficientSupervisedTokens {
                loss_tokens,
                min_required: self.config.min_supervised_tokens,
            });
        }

        let last_idx = len - 1;
        let last_loss = loss_mask[last_idx];
        if !is_split && self.config.require_eos_unmasked && last_loss == 0 {
            errors.push(LossMaskViolation::EosMasked {
                last_token_idx: last_idx,
            });
        } else if is_split && !self.config.train_split_eod && last_loss == 1 {
            errors.push(LossMaskViolation::SplitEodUnmasked {
                last_token_idx: last_idx,
            });
        }

        let loss_density = loss_tokens as f64 / len as f64;
        LossMaskReport {
            passed: errors.is_empty(),
            total_tokens: len,
            loss_tokens,
            loss_density,
            errors,
        }
    }

    /// Validates a batch of borrowed [`LossMaskSample`]s concurrently with Rayon
    /// while preserving input order.
    #[must_use]
    pub fn validate_batch(&self, samples: &[LossMaskSample<'_>]) -> Vec<LossMaskReport> {
        samples
            .par_iter()
            .map(|sample| self.validate(sample.role_mask, sample.loss_mask, sample.is_split))
            .collect()
    }

    fn collect_role_leakage(
        role_mask: &[u8],
        loss_mask: &[u8],
        errors: &mut Vec<LossMaskViolation>,
    ) {
        let mut first_idx = [None::<usize>; 4];
        let mut counts = [0usize; 4];

        for (idx, (&role, &loss)) in role_mask.iter().zip(loss_mask.iter()).enumerate() {
            if loss == 1 && role <= 3 && role != Role::Assistant.as_u8() {
                let slot = usize::from(role);
                if first_idx[slot].is_none() {
                    first_idx[slot] = Some(idx);
                }
                counts[slot] += 1;
            }
        }

        for role in [Role::System, Role::User, Role::Tool] {
            let slot = usize::from(role.as_u8());
            if let Some(first_token_idx) = first_idx[slot] {
                errors.push(LossMaskViolation::PromptOrToolLeakage {
                    role,
                    first_token_idx,
                    leaked_tokens: counts[slot],
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SYS: u8 = Role::System.as_u8();
    const USR: u8 = Role::User.as_u8();
    const AST: u8 = Role::Assistant.as_u8();
    const TOL: u8 = Role::Tool.as_u8();

    #[test]
    fn accepts_valid_complete_and_split_samples() {
        let contract = LossMaskContract::new();

        let roles = [SYS, USR, AST, AST, TOL, AST, AST];
        let loss = [0, 0, 1, 1, 0, 1, 1];
        let report = contract.validate(&roles, &loss, false);
        assert!(report.passed);
        assert_eq!(report.loss_tokens, 4);
        assert!(report.errors.is_empty());

        // Split chunk with trailing EOD masked (`0`) passes when `train_split_eod == false`.
        let split_loss = [0, 0, 1, 1, 0, 1, 0];
        let split_report = contract.validate(&roles, &split_loss, true);
        assert!(split_report.passed);
    }

    #[test]
    fn catches_role_leakage_non_binary_zero_loss_and_eos_violations() {
        let contract = LossMaskContract::new();

        // Single-token User and Tool leakage.
        let roles = [USR, AST, TOL, AST];
        let leaked = [1, 1, 1, 1];
        let r = contract.validate(&roles, &leaked, false);
        assert!(!r.passed);
        assert!(r.errors.contains(&LossMaskViolation::PromptOrToolLeakage {
            role: Role::User,
            first_token_idx: 0,
            leaked_tokens: 1,
        }));
        assert!(r.errors.contains(&LossMaskViolation::PromptOrToolLeakage {
            role: Role::Tool,
            first_token_idx: 2,
            leaked_tokens: 1,
        }));

        // Non-binary value `2`.
        let non_bin = contract.validate(&[USR, AST], &[0, 2], false);
        assert!(non_bin
            .errors
            .contains(&LossMaskViolation::NonBinaryLossValue {
                first_token_idx: 1,
                value: 2,
            }));

        // All-zero mask & EOS masked.
        let all_zero = contract.validate(&[USR, AST], &[0, 0], false);
        assert!(!all_zero.passed);
        assert!(all_zero
            .errors
            .contains(&LossMaskViolation::EosMasked { last_token_idx: 1 }));

        // Split chunk with unmasked trailing EOD.
        let split_bad = contract.validate(&[USR, AST, AST], &[0, 1, 1], true);
        assert!(split_bad
            .errors
            .contains(&LossMaskViolation::SplitEodUnmasked { last_token_idx: 2 }));
    }
}
