//! Tool-output log bloat detection (oversized logs, repeated progress lines,
//! ANSI escape spam, and binary garbage) with optional head/tail truncation.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use traceguard_core::{
    AuditFinding, AuditReport, AuditRule, Result, Role, Severity, Trajectory, TrajectoryTransform,
};

/// Action taken by [`LogBloatCleaner`] when a bloated [`Role::Tool`] output is
/// detected during [`TrajectoryTransform::apply`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BloatAction {
    /// Record findings on the [`AuditReport`] without modifying tool outputs.
    FlagOnly,
    /// Strip ANSI spam (when enabled) and preserve the leading `head_chars` and
    /// trailing `tail_chars` separated by an explicit omission marker.
    #[default]
    HeadTailTruncate,
}

/// Specific bloat condition triggered for a [`Role::Tool`] output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BloatKind {
    /// Character count exceeded `max_tool_output_chars`.
    OversizedOutput,
    /// High ratio of repeated/progress lines or excessive `\r` overwrites.
    RepeatedProgressLines,
    /// Excessive ANSI terminal escape sequences.
    AnsiEscapeSpam,
    /// High ratio of non-printable control bytes, NULs, or `\u{FFFD}` characters.
    BinaryGarbage,
}

impl BloatKind {
    /// Returns a concise stable label for this bloat kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OversizedOutput => "oversized_output",
            Self::RepeatedProgressLines => "repeated_progress_lines",
            Self::AnsiEscapeSpam => "ansi_escape_spam",
            Self::BinaryGarbage => "binary_garbage",
        }
    }
}

/// Serializable thresholds and cleaning policy for [`LogBloatCleaner`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LogBloatConfig {
    /// Maximum allowed character count for a single tool output (default: `16_384`).
    pub max_tool_output_chars: usize,
    /// Leading characters preserved when truncating (default: `4_096`).
    pub head_chars: usize,
    /// Trailing characters preserved when truncating (default: `4_096`).
    pub tail_chars: usize,
    /// Minimum non-empty lines required before computing repeated-line ratio (default: `20`).
    pub min_lines_for_repeat_check: usize,
    /// Repeated normalized-line ratio threshold in `[0.0, 1.0]` (default: `0.70`).
    pub max_repeated_line_ratio: f64,
    /// Maximum `\r` carriage-return progress overwrites before flagging (default: `50`).
    pub max_carriage_returns: usize,
    /// Maximum ANSI escape sequences before flagging (default: `100`).
    pub max_ansi_sequences: usize,
    /// Non-printable / replacement character ratio threshold in `[0.0, 1.0]` (default: `0.10`).
    pub max_binary_char_ratio: f64,
    /// Whether to strip ANSI escape codes during [`BloatAction::HeadTailTruncate`]
    /// (default: `true`).
    pub strip_ansi_on_truncate: bool,
    /// Action taken on bloated outputs during transform application
    /// (default: [`BloatAction::HeadTailTruncate`]).
    pub action: BloatAction,
    /// Severity emitted for bloat findings (default: [`Severity::Warning`]).
    pub severity: Severity,
}

impl Default for LogBloatConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl LogBloatConfig {
    /// Creates a [`LogBloatConfig`] with recommended defaults.
    #[must_use]
    pub fn new() -> Self {
        Self {
            max_tool_output_chars: 16_384,
            head_chars: 4_096,
            tail_chars: 4_096,
            min_lines_for_repeat_check: 20,
            max_repeated_line_ratio: 0.70,
            max_carriage_returns: 50,
            max_ansi_sequences: 100,
            max_binary_char_ratio: 0.10,
            strip_ansi_on_truncate: true,
            action: BloatAction::HeadTailTruncate,
            severity: Severity::Warning,
        }
    }

    /// Sets the maximum allowed tool output character length.
    #[must_use]
    pub fn with_max_tool_output_chars(mut self, max_chars: usize) -> Self {
        self.max_tool_output_chars = max_chars;
        self
    }

    /// Sets the `(head_chars, tail_chars)` window preserved during truncation.
    #[must_use]
    pub fn with_head_tail_chars(mut self, head_chars: usize, tail_chars: usize) -> Self {
        self.head_chars = head_chars;
        self.tail_chars = tail_chars;
        self
    }

    /// Sets the [`BloatAction`] performed during [`TrajectoryTransform::apply`].
    #[must_use]
    pub fn with_action(mut self, action: BloatAction) -> Self {
        self.action = action;
        self
    }

    /// Sets the [`Severity`] emitted for bloat findings.
    #[must_use]
    pub fn with_severity(mut self, severity: Severity) -> Self {
        self.severity = severity;
        self
    }

    /// Controls whether ANSI escape sequences are stripped on truncation.
    #[must_use]
    pub fn with_strip_ansi_on_truncate(mut self, strip: bool) -> Self {
        self.strip_ansi_on_truncate = strip;
        self
    }
}

/// Diagnostic measurements produced by [`LogBloatCleaner::analyze`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BloatDiagnostics {
    /// Total Unicode scalar count of the inspected tool output.
    pub total_chars: usize,
    /// Number of non-empty lines (splitting on `\n` and `\r`).
    pub non_empty_lines: usize,
    /// Fraction of non-empty lines that duplicate an earlier normalized line.
    pub repeated_line_ratio: f64,
    /// Number of `\r` carriage-return characters observed.
    pub carriage_return_count: usize,
    /// Number of ANSI CSI/OSC escape sequences observed.
    pub ansi_sequence_count: usize,
    /// Fraction of non-printable control / `\u{FFFD}` characters.
    pub binary_char_ratio: f64,
    /// All [`BloatKind`] thresholds exceeded by this output.
    pub triggers: Vec<BloatKind>,
}

impl BloatDiagnostics {
    /// Returns `true` if any bloat threshold was triggered.
    #[must_use]
    pub fn is_bloated(&self) -> bool {
        !self.triggers.is_empty()
    }
}

/// Detects bloated [`Role::Tool`] outputs (oversized logs, progress-bar spam,
/// ANSI escape floods, and binary garbage) and optionally applies UTF-8 safe
/// head/tail truncation to preserve the error context while removing noise.
#[derive(Debug, Clone, Default)]
pub struct LogBloatCleaner {
    config: LogBloatConfig,
}

impl LogBloatCleaner {
    /// Creates a [`LogBloatCleaner`] with [`LogBloatConfig::new`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a [`LogBloatCleaner`] from an explicit [`LogBloatConfig`].
    #[must_use]
    pub fn from_config(config: LogBloatConfig) -> Self {
        Self { config }
    }

    /// Returns the active [`LogBloatConfig`].
    #[must_use]
    pub fn config(&self) -> &LogBloatConfig {
        &self.config
    }

    /// Computes bloat diagnostics for a single tool output string.
    #[must_use]
    pub fn analyze(&self, text: &str) -> BloatDiagnostics {
        let mut total_chars = 0usize;
        let mut carriage_return_count = 0usize;
        let mut binary_chars = 0usize;

        for ch in text.chars() {
            total_chars += 1;
            if ch == '\r' {
                carriage_return_count += 1;
            } else if ch == '\0'
                || ch == '\u{FFFD}'
                || (ch.is_control() && !matches!(ch, '\n' | '\t' | '\x1b'))
            {
                binary_chars += 1;
            }
        }

        let ansi_sequence_count = Self::count_ansi_sequences(text);
        let (non_empty_lines, repeated_line_ratio) = Self::measure_line_repetition(text);
        let binary_char_ratio = if total_chars >= 32 {
            binary_chars as f64 / total_chars as f64
        } else {
            0.0
        };

        let mut triggers = Vec::new();
        if total_chars > self.config.max_tool_output_chars {
            triggers.push(BloatKind::OversizedOutput);
        }
        if (non_empty_lines >= self.config.min_lines_for_repeat_check
            && repeated_line_ratio >= self.config.max_repeated_line_ratio)
            || carriage_return_count >= self.config.max_carriage_returns
        {
            triggers.push(BloatKind::RepeatedProgressLines);
        }
        if ansi_sequence_count >= self.config.max_ansi_sequences {
            triggers.push(BloatKind::AnsiEscapeSpam);
        }
        if binary_char_ratio >= self.config.max_binary_char_ratio {
            triggers.push(BloatKind::BinaryGarbage);
        }

        BloatDiagnostics {
            total_chars,
            non_empty_lines,
            repeated_line_ratio,
            carriage_return_count,
            ansi_sequence_count,
            binary_char_ratio,
            triggers,
        }
    }

    /// Cleans a bloated tool output using UTF-8 safe head/tail truncation (and
    /// optional ANSI escape stripping).
    #[must_use]
    pub fn truncate_head_tail(&self, text: &str) -> String {
        let cleaned = if self.config.strip_ansi_on_truncate {
            Self::strip_ansi_escapes(text)
        } else {
            text.to_string()
        };

        let total = cleaned.chars().count();
        let keep = self
            .config
            .head_chars
            .saturating_add(self.config.tail_chars);
        if total <= keep {
            return cleaned;
        }

        let head_end_byte = cleaned
            .char_indices()
            .nth(self.config.head_chars)
            .map_or(cleaned.len(), |(idx, _)| idx);
        let tail_start_byte = if self.config.tail_chars == 0 {
            cleaned.len()
        } else {
            cleaned
                .char_indices()
                .nth(total - self.config.tail_chars)
                .map_or(0, |(idx, _)| idx)
        };
        let omitted = total - keep;

        format!(
            "{}\n...[traceguard: omitted {omitted} chars]...\n{}",
            &cleaned[..head_end_byte],
            &cleaned[tail_start_byte..]
        )
    }

    /// Strips ANSI CSI (`ESC[...`) and OSC (`ESC]...`) escape sequences.
    #[must_use]
    pub fn strip_ansi_escapes(text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        let mut chars = text.chars().peekable();
        while let Some(ch) = chars.next() {
            if ch != '\x1b' {
                out.push(ch);
                continue;
            }
            match chars.peek() {
                Some(&'[') => {
                    chars.next();
                    for next in chars.by_ref() {
                        if ('@'..='~').contains(&next) {
                            break;
                        }
                    }
                }
                Some(&']') => {
                    chars.next();
                    while let Some(next) = chars.next() {
                        if next == '\x07' {
                            break;
                        }
                        if next == '\x1b' && chars.peek() == Some(&'\\') {
                            chars.next();
                            break;
                        }
                    }
                }
                _ => {}
            }
        }
        out
    }

    fn count_ansi_sequences(text: &str) -> usize {
        let bytes = text.as_bytes();
        let mut count = 0;
        let mut i = 0;
        while i + 1 < bytes.len() {
            if bytes[i] == 0x1b && matches!(bytes[i + 1], b'[' | b']') {
                count += 1;
                i += 2;
            } else {
                i += 1;
            }
        }
        count
    }

    fn measure_line_repetition(text: &str) -> (usize, f64) {
        let mut unique = HashSet::new();
        let mut total = 0usize;
        for line in text.split(['\n', '\r']) {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            total += 1;
            unique.insert(Self::normalize_progress_line(trimmed));
        }
        if total == 0 {
            (0, 0.0)
        } else {
            let ratio = 1.0 - (unique.len() as f64 / total as f64);
            (total, ratio)
        }
    }

    fn normalize_progress_line(line: &str) -> String {
        let mut out = String::with_capacity(line.len().min(128));
        let mut prev_digit = false;
        for ch in line.chars().take(128) {
            if ch.is_ascii_digit() {
                if !prev_digit {
                    out.push('#');
                    prev_digit = true;
                }
            } else {
                out.push(ch);
                prev_digit = false;
            }
        }
        out
    }

    fn build_finding(&self, step_idx: usize, diag: &BloatDiagnostics) -> AuditFinding {
        let kinds: Vec<&str> = diag.triggers.iter().map(|k| k.as_str()).collect();
        let message = format!(
            "bloated tool output ({} chars; triggers: {})",
            diag.total_chars,
            kinds.join(", ")
        );
        let evidence = format!(
            "chars={}, repeat_ratio={:.2}, cr={}, ansi={}, binary_ratio={:.2}",
            diag.total_chars,
            diag.repeated_line_ratio,
            diag.carriage_return_count,
            diag.ansi_sequence_count,
            diag.binary_char_ratio
        );
        let finding = match self.config.severity {
            Severity::Critical => AuditFinding::critical(self.rule_id(), message),
            Severity::Warning => AuditFinding::warning(self.rule_id(), message),
        };
        finding.with_step(step_idx).with_evidence(evidence)
    }
}

impl AuditRule for LogBloatCleaner {
    fn rule_id(&self) -> &'static str {
        "denoise.log_bloat"
    }

    fn description(&self) -> &'static str {
        "Detects oversized, repetitive, ANSI-flooded, or binary-corrupted tool outputs."
    }

    fn evaluate(&self, trajectory: &Trajectory) -> Vec<AuditFinding> {
        let mut findings = Vec::new();
        for (step_idx, step) in trajectory.steps.iter().enumerate() {
            if step.role != Role::Tool {
                continue;
            }
            let diag = self.analyze(&step.content);
            if diag.is_bloated() {
                findings.push(self.build_finding(step_idx, &diag));
            }
        }
        findings
    }
}

impl TrajectoryTransform for LogBloatCleaner {
    fn transform_id(&self) -> &'static str {
        self.rule_id()
    }

    fn description(&self) -> &'static str {
        AuditRule::description(self)
    }

    fn apply(&self, trajectory: &mut Trajectory, report: &mut AuditReport) -> Result<()> {
        let mut mutated = false;
        for (step_idx, step) in trajectory.steps.iter_mut().enumerate() {
            if step.role != Role::Tool {
                continue;
            }
            let diag = self.analyze(&step.content);
            if !diag.is_bloated() {
                continue;
            }
            report.add_finding(self.build_finding(step_idx, &diag));
            if self.config.action == BloatAction::HeadTailTruncate {
                step.content = self.truncate_head_tail(&step.content);
                mutated = true;
            }
        }
        if mutated {
            let stripped = report.metrics.stripped_verifier_fields;
            report.metrics = trajectory.metrics();
            report.metrics.stripped_verifier_fields = stripped;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use traceguard_core::Step;

    use super::*;

    #[test]
    fn truncates_oversized_and_progress_bar_tool_logs() {
        let mut progress = String::from("HEADER_START\n");
        for pct in 0..80 {
            progress.push_str(&format!("Downloading package... {pct}%\r"));
        }
        progress.push_str("\nAssertionError: expected 42");

        let mut traj = Trajectory::new("bloat-1");
        traj.steps = vec![Step::tool(Some("c1".to_string()), progress)];

        let cleaner = LogBloatCleaner::from_config(
            LogBloatConfig::new()
                .with_max_tool_output_chars(200)
                .with_head_tail_chars(40, 40),
        );
        let mut report = AuditReport::new(&traj);
        cleaner
            .apply(&mut traj, &mut report)
            .expect("apply log bloat cleaner");

        assert!(report.passed);
        assert_eq!(report.warning_count(), 1);
        assert!(traj.steps[0].content.starts_with("HEADER_START"));
        assert!(traj.steps[0].content.contains("omitted"));
        assert!(traj.steps[0]
            .content
            .ends_with("AssertionError: expected 42"));
    }

    #[test]
    fn flags_ansi_spam_and_allows_normal_tool_output() {
        let ansi_spam = "\x1b[31merr\x1b[0m\n".repeat(60);
        let cleaner = LogBloatCleaner::from_config(
            LogBloatConfig::new()
                .with_action(BloatAction::FlagOnly)
                .with_severity(Severity::Critical),
        );

        let diag = cleaner.analyze(&ansi_spam);
        assert!(diag.triggers.contains(&BloatKind::AnsiEscapeSpam));
        assert_eq!(
            LogBloatCleaner::strip_ansi_escapes("\x1b[32mok\x1b[0m"),
            "ok"
        );

        let mut clean = Trajectory::new("clean-log");
        clean.steps = vec![Step::tool(Some("c1".to_string()), "3 passed in 0.14s")];
        assert!(cleaner.evaluate(&clean).is_empty());
    }
}
