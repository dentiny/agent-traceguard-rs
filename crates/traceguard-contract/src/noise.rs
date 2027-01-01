//! Detection of degenerate repeated-token runs and long base64/hex encoded
//! blobs inside supervised (`loss_mask == 1` / `Role::Assistant`) spans.

use serde::{Deserialize, Serialize};
use traceguard_core::{AuditFinding, AuditRule, Role, Severity, Trajectory};

/// Stable rule identifier emitted by [`SupervisedNoiseDetector`].
pub const SUPERVISED_NOISE_RULE_ID: &str = "contract.supervised_noise";

/// Serializable thresholds controlling [`SupervisedNoiseDetector`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SupervisedNoiseConfig {
    /// Minimum consecutive identical token IDs within `loss_mask == 1` to flag
    /// as degenerate repetition (`0` disables; default: `32`).
    pub max_repeated_token_run: usize,
    /// Minimum contiguous hex-digit token length in supervised text to flag as
    /// a hex blob (`0` disables; default: `256`, safely above 64-char SHA-256).
    pub max_hex_blob_chars: usize,
    /// Minimum contiguous mixed-case/alphanumeric Base64 token length in
    /// supervised text to flag as a Base64 blob (`0` disables; default: `512`).
    pub max_base64_blob_chars: usize,
    /// Severity used when emitting [`AuditFinding`]s (default: [`Severity::Critical`]).
    pub severity: Severity,
}

impl Default for SupervisedNoiseConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl SupervisedNoiseConfig {
    /// Creates a [`SupervisedNoiseConfig`] with recommended defaults.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            max_repeated_token_run: 32,
            max_hex_blob_chars: 256,
            max_base64_blob_chars: 512,
            severity: Severity::Critical,
        }
    }

    /// Sets the repeated supervised token-ID run threshold (`0` disables).
    #[must_use]
    pub const fn with_max_repeated_token_run(mut self, max_run: usize) -> Self {
        self.max_repeated_token_run = max_run;
        self
    }

    /// Sets the minimum hex blob length (`0` disables).
    #[must_use]
    pub const fn with_max_hex_blob_chars(mut self, max_chars: usize) -> Self {
        self.max_hex_blob_chars = max_chars;
        self
    }

    /// Sets the minimum Base64 blob length (`0` disables).
    #[must_use]
    pub const fn with_max_base64_blob_chars(mut self, max_chars: usize) -> Self {
        self.max_base64_blob_chars = max_chars;
        self
    }

    /// Sets the [`Severity`] used when converting violations into findings.
    #[must_use]
    pub const fn with_severity(mut self, severity: Severity) -> Self {
        self.severity = severity;
        self
    }
}

/// Specific supervised-span noise violation detected by [`SupervisedNoiseDetector`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SupervisedNoiseViolation {
    /// `input_ids.len()` did not equal `loss_mask.len()`.
    LengthMismatch {
        /// Length of `input_ids`.
        input_len: usize,
        /// Length of `loss_mask`.
        loss_len: usize,
    },
    /// Degenerate consecutive repetition of the same supervised token ID.
    RepeatedTokenRun {
        /// Repeated token ID.
        token_id: u32,
        /// Token index where the repeated run started.
        start_token_idx: usize,
        /// Total length of the consecutive supervised run.
        run_len: usize,
    },
    /// Contiguous high-length hexadecimal blob in supervised assistant text.
    HexEncodedBlob {
        /// Optional step index in `Trajectory::steps`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        step_index: Option<usize>,
        /// Length in characters of the matched hex blob.
        char_len: usize,
    },
    /// Contiguous high-length Base64 blob in supervised assistant text.
    Base64EncodedBlob {
        /// Optional step index in `Trajectory::steps`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        step_index: Option<usize>,
        /// Length in characters of the matched Base64 blob.
        char_len: usize,
    },
}

/// Token-level supervised noise validation report with supervision density metrics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SupervisedNoiseReport {
    /// `true` iff `errors` is empty.
    pub passed: bool,
    /// Total number of tokens inspected.
    pub total_tokens: usize,
    /// Count of tokens with `loss_mask == 1`.
    pub loss_tokens: usize,
    /// Fraction `loss_tokens / total_tokens` (`0.0` for empty inputs).
    pub loss_density: f64,
    /// All noise violations detected in supervised spans.
    pub errors: Vec<SupervisedNoiseViolation>,
}

impl SupervisedNoiseReport {
    /// Converts all recorded violations into [`AuditFinding`] entries.
    #[must_use]
    pub fn to_findings(&self, severity: Severity) -> Vec<AuditFinding> {
        self.errors
            .iter()
            .map(|err| {
                let message = format!("{err:?}");
                let mut finding = match severity {
                    Severity::Critical => AuditFinding::critical(SUPERVISED_NOISE_RULE_ID, message),
                    Severity::Warning => AuditFinding::warning(SUPERVISED_NOISE_RULE_ID, message),
                };
                if let SupervisedNoiseViolation::HexEncodedBlob {
                    step_index: Some(idx),
                    ..
                }
                | SupervisedNoiseViolation::Base64EncodedBlob {
                    step_index: Some(idx),
                    ..
                } = err
                {
                    finding = finding.with_step(*idx);
                }
                finding.with_evidence(format!(
                    "loss_tokens={}/{}, density={:.4}",
                    self.loss_tokens, self.total_tokens, self.loss_density
                ))
            })
            .collect()
    }
}

/// Detects degenerate token repetition in tokenized `(input_ids, loss_mask)`
/// arrays and long encoded hex/Base64 blobs in supervised [`Role::Assistant`]
/// text and reasoning traces.
#[derive(Debug, Clone, Copy, Default)]
pub struct SupervisedNoiseDetector {
    config: SupervisedNoiseConfig,
}

impl SupervisedNoiseDetector {
    /// Creates a [`SupervisedNoiseDetector`] with [`SupervisedNoiseConfig::new`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            config: SupervisedNoiseConfig::new(),
        }
    }

    /// Creates a [`SupervisedNoiseDetector`] from an explicit [`SupervisedNoiseConfig`].
    #[must_use]
    pub const fn from_config(config: SupervisedNoiseConfig) -> Self {
        Self { config }
    }

    /// Returns the active [`SupervisedNoiseConfig`].
    #[must_use]
    pub const fn config(&self) -> &SupervisedNoiseConfig {
        &self.config
    }

    /// Scans tokenized `(input_ids, loss_mask)` slices for degenerate consecutive
    /// repeated token runs inside `loss_mask == 1` spans.
    #[must_use]
    pub fn inspect_tokens(&self, input_ids: &[u32], loss_mask: &[u8]) -> SupervisedNoiseReport {
        if input_ids.len() != loss_mask.len() {
            return SupervisedNoiseReport {
                passed: false,
                total_tokens: input_ids.len().max(loss_mask.len()),
                loss_tokens: 0,
                loss_density: 0.0,
                errors: vec![SupervisedNoiseViolation::LengthMismatch {
                    input_len: input_ids.len(),
                    loss_len: loss_mask.len(),
                }],
            };
        }

        let len = input_ids.len();
        let threshold = self.config.max_repeated_token_run;
        let mut loss_tokens = 0usize;
        let mut errors = Vec::new();

        let mut run_token: Option<u32> = None;
        let mut run_start = 0usize;
        let mut run_len = 0usize;

        for (idx, (&tok, &mask)) in input_ids.iter().zip(loss_mask.iter()).enumerate() {
            if mask == 1 {
                loss_tokens += 1;
                if run_token == Some(tok) {
                    run_len += 1;
                } else {
                    Self::flush_run(run_token, run_start, run_len, threshold, &mut errors);
                    run_token = Some(tok);
                    run_start = idx;
                    run_len = 1;
                }
            } else {
                Self::flush_run(run_token, run_start, run_len, threshold, &mut errors);
                run_token = None;
                run_len = 0;
            }
        }
        Self::flush_run(run_token, run_start, run_len, threshold, &mut errors);

        let loss_density = if len == 0 {
            0.0
        } else {
            loss_tokens as f64 / len as f64
        };

        SupervisedNoiseReport {
            passed: errors.is_empty(),
            total_tokens: len,
            loss_tokens,
            loss_density,
            errors,
        }
    }

    /// Scans a supervised text slice for long contiguous hex or Base64 blobs.
    #[must_use]
    pub fn inspect_text(
        &self,
        text: &str,
        step_index: Option<usize>,
    ) -> Vec<SupervisedNoiseViolation> {
        let mut violations = Vec::new();
        for raw_token in text.split_whitespace() {
            let token = raw_token.trim_matches(|c: char| {
                matches!(
                    c,
                    '\'' | '"' | '`' | ',' | ';' | ':' | '(' | ')' | '[' | ']' | '{' | '}'
                )
            });
            if token.starts_with("http://") || token.starts_with("https://") {
                continue;
            }

            let hex_candidate = token
                .strip_prefix("0x")
                .or_else(|| token.strip_prefix("0X"))
                .unwrap_or(token);
            if self.config.max_hex_blob_chars > 0
                && hex_candidate.len() >= self.config.max_hex_blob_chars
                && hex_candidate.bytes().all(|b| b.is_ascii_hexdigit())
            {
                violations.push(SupervisedNoiseViolation::HexEncodedBlob {
                    step_index,
                    char_len: hex_candidate.len(),
                });
                continue;
            }

            if self.config.max_base64_blob_chars > 0
                && token.len() >= self.config.max_base64_blob_chars
                && Self::is_high_entropy_base64(token)
            {
                violations.push(SupervisedNoiseViolation::Base64EncodedBlob {
                    step_index,
                    char_len: token.len(),
                });
            }
        }
        violations
    }

    fn flush_run(
        run_token: Option<u32>,
        run_start: usize,
        run_len: usize,
        threshold: usize,
        errors: &mut Vec<SupervisedNoiseViolation>,
    ) {
        if threshold > 0 && run_len >= threshold {
            if let Some(token_id) = run_token {
                errors.push(SupervisedNoiseViolation::RepeatedTokenRun {
                    token_id,
                    start_token_idx: run_start,
                    run_len,
                });
            }
        }
    }

    fn is_high_entropy_base64(token: &str) -> bool {
        let mut has_upper = false;
        let mut has_lower = false;
        let mut has_digit = false;

        for b in token.bytes() {
            if b.is_ascii_uppercase() {
                has_upper = true;
            } else if b.is_ascii_lowercase() {
                has_lower = true;
            } else if b.is_ascii_digit() {
                has_digit = true;
            } else if !matches!(b, b'+' | b'/' | b'=' | b'_' | b'-') {
                return false;
            }
        }

        has_upper && has_lower && has_digit
    }
}

impl AuditRule for SupervisedNoiseDetector {
    fn rule_id(&self) -> &'static str {
        SUPERVISED_NOISE_RULE_ID
    }

    fn description(&self) -> &'static str {
        "Detects long hex/Base64 blobs in supervised assistant text and reasoning."
    }

    fn evaluate(&self, trajectory: &Trajectory) -> Vec<AuditFinding> {
        let mut findings = Vec::new();
        for (step_idx, step) in trajectory.steps.iter().enumerate() {
            if step.role != Role::Assistant {
                continue;
            }
            for violation in self.inspect_text(&step.content, Some(step_idx)) {
                findings.push(self.violation_to_finding(step_idx, &violation));
            }
            if let Some(reasoning) = step.reasoning.as_deref() {
                for violation in self.inspect_text(reasoning, Some(step_idx)) {
                    findings.push(self.violation_to_finding(step_idx, &violation));
                }
            }
        }
        findings
    }
}

impl SupervisedNoiseDetector {
    fn violation_to_finding(
        &self,
        step_idx: usize,
        violation: &SupervisedNoiseViolation,
    ) -> AuditFinding {
        let message =
            format!("detected encoded noise in supervised assistant span ({violation:?})");
        let finding = match self.config.severity {
            Severity::Critical => AuditFinding::critical(self.rule_id(), message),
            Severity::Warning => AuditFinding::warning(self.rule_id(), message),
        };
        finding.with_step(step_idx)
    }
}

#[cfg(test)]
mod tests {
    use traceguard_core::Step;

    use super::*;

    #[test]
    fn flags_supervised_repeated_tokens_but_ignores_unsupervised_padding() {
        let detector = SupervisedNoiseDetector::new();

        // 40 identical unsupervised pad tokens (`loss_mask == 0`) must pass.
        let mut ids = vec![0u32; 40];
        let mut mask = vec![0u8; 40];
        ids.extend([10, 11, 12, 13]);
        mask.extend([1, 1, 1, 1]);
        assert!(detector.inspect_tokens(&ids, &mask).passed);

        // 36 identical supervised tokens (`loss_mask == 1`) must fail.
        let bad_ids = vec![777u32; 36];
        let bad_mask = vec![1u8; 36];
        let report = detector.inspect_tokens(&bad_ids, &bad_mask);
        assert!(!report.passed);
        assert_eq!(report.loss_tokens, 36);
        assert_eq!(
            report.errors,
            vec![SupervisedNoiseViolation::RepeatedTokenRun {
                token_id: 777,
                start_token_idx: 0,
                run_len: 36,
            }]
        );
    }

    #[test]
    fn flags_hex_and_base64_blobs_while_allowing_sha256_and_urls() {
        let detector = SupervisedNoiseDetector::new();
        let hex_blob = "deadbeef01234567".repeat(20); // 320 chars
        let b64_blob = "AbCdEf0123456789+/".repeat(32); // 576 chars

        let mut noisy = Trajectory::new("noisy-1");
        noisy.steps = vec![Step::assistant(format!("dump: {hex_blob}"))
            .with_reasoning(format!("encoded: {b64_blob}"))];
        assert_eq!(detector.evaluate(&noisy).len(), 2);

        let sha256 = "a1b2c3d4".repeat(8); // 64 chars
        let long_url = format!("https://example.com/{}", "AbCd0123".repeat(80));
        let mut clean = Trajectory::new("clean-1");
        clean.steps = vec![Step::assistant(format!("sha={sha256} url={long_url}"))];
        assert!(detector.evaluate(&clean).is_empty());
    }
}
