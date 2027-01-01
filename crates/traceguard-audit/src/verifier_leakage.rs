//! Single-pass Aho-Corasick detection of verifier, grader, and gold-patch
//! leakage in assistant reasoning and responses.

use aho_corasick::{AhoCorasick, AhoCorasickBuilder};
use serde::{Deserialize, Serialize};
use traceguard_core::{AuditFinding, AuditRule, Result, Role, TraceError, Trajectory};

/// A labeled literal signature scanned by [`VerifierLeakageRule`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LeakageSignature {
    /// Category name included in emitted findings (for example, `"gold_patch_leak"`).
    pub category: String,
    /// Literal pattern matched ASCII case-insensitively in a single pass.
    pub pattern: String,
}

impl LeakageSignature {
    /// Creates a new [`LeakageSignature`].
    #[must_use]
    pub fn new(category: impl Into<String>, pattern: impl Into<String>) -> Self {
        Self {
            category: category.into(),
            pattern: pattern.into(),
        }
    }
}

/// Structured, serializable catalog of verifier, grader, gold-patch, and oracle
/// leakage signatures.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LeakageSignatureCatalog {
    /// Verifier status and banner markers (for example, `"verifier_score"`).
    #[serde(default)]
    pub verifier_markers: Vec<String>,
    /// Grader output markers (for example, `"grader_output"`, `"[grader]"`).
    #[serde(default)]
    pub grader_outputs: Vec<String>,
    /// Gold-patch and reference-answer markers (for example, `"gold_patch"`).
    #[serde(default)]
    pub gold_patch_leaks: Vec<String>,
    /// Oracle answer and solution markers (for example, `"oracle_answer"`).
    #[serde(default)]
    pub oracle_leaks: Vec<String>,
    /// Additional user-defined signatures (such as benchmark canaries).
    #[serde(default)]
    pub custom: Vec<LeakageSignature>,
}

impl Default for LeakageSignatureCatalog {
    fn default() -> Self {
        Self::new()
    }
}

impl LeakageSignatureCatalog {
    /// Creates a [`LeakageSignatureCatalog`] populated with default
    /// verifier, grader, gold-patch, and oracle leakage markers.
    #[must_use]
    pub fn new() -> Self {
        Self {
            verifier_markers: Self::owned(&[
                "verifier_score",
                "verifier_output",
                "verifier_result",
                "verifier_passed",
                "verifier_exit_code",
                "[verifier]",
                "=== verifier",
            ]),
            grader_outputs: Self::owned(&[
                "grader_score",
                "grader_output",
                "grader_result",
                "[grader]",
                "=== grader",
                "hidden_tests",
            ]),
            gold_patch_leaks: Self::owned(&[
                "gold_patch",
                "test_patch",
                "reference_patch",
                "solution_patch",
                "ground_truth_patch",
                "expected_stdout",
                "expected_stderr",
                "expected_answer",
            ]),
            oracle_leaks: Self::owned(&[
                "oracle_answer",
                "oracle_solution",
                "oracle_patch",
                "[oracle]",
            ]),
            custom: Vec::new(),
        }
    }

    /// Creates an empty [`LeakageSignatureCatalog`] for purely custom rule sets.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            verifier_markers: Vec::new(),
            grader_outputs: Vec::new(),
            gold_patch_leaks: Vec::new(),
            oracle_leaks: Vec::new(),
            custom: Vec::new(),
        }
    }

    /// Appends a verifier marker pattern.
    #[must_use]
    pub fn with_verifier_marker(mut self, pattern: impl Into<String>) -> Self {
        self.verifier_markers.push(pattern.into());
        self
    }

    /// Appends a grader output pattern.
    #[must_use]
    pub fn with_grader_output(mut self, pattern: impl Into<String>) -> Self {
        self.grader_outputs.push(pattern.into());
        self
    }

    /// Appends a gold-patch / reference-answer leakage pattern.
    #[must_use]
    pub fn with_gold_patch_leak(mut self, pattern: impl Into<String>) -> Self {
        self.gold_patch_leaks.push(pattern.into());
        self
    }

    /// Appends an oracle leakage pattern.
    #[must_use]
    pub fn with_oracle_leak(mut self, pattern: impl Into<String>) -> Self {
        self.oracle_leaks.push(pattern.into());
        self
    }

    /// Appends a custom [`LeakageSignature`] (for example, a benchmark canary).
    #[must_use]
    pub fn with_custom(mut self, signature: LeakageSignature) -> Self {
        self.custom.push(signature);
        self
    }

    /// Flattens all non-empty entries into labeled [`LeakageSignature`]s.
    #[must_use]
    pub fn to_signatures(&self) -> Vec<LeakageSignature> {
        let mut out = Vec::with_capacity(
            self.verifier_markers.len()
                + self.grader_outputs.len()
                + self.gold_patch_leaks.len()
                + self.oracle_leaks.len()
                + self.custom.len(),
        );
        Self::push_category("verifier_marker", &self.verifier_markers, &mut out);
        Self::push_category("grader_output", &self.grader_outputs, &mut out);
        Self::push_category("gold_patch_leak", &self.gold_patch_leaks, &mut out);
        Self::push_category("oracle_leak", &self.oracle_leaks, &mut out);
        for sig in &self.custom {
            if !sig.pattern.is_empty() {
                out.push(sig.clone());
            }
        }
        out
    }

    fn push_category(category: &str, patterns: &[String], out: &mut Vec<LeakageSignature>) {
        for pattern in patterns {
            if !pattern.is_empty() {
                out.push(LeakageSignature::new(category, pattern.clone()));
            }
        }
    }

    fn owned(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
    }
}

/// Audit rule that performs single-pass multi-pattern scanning over assistant
/// responses and reasoning traces using an [`AhoCorasick`] automaton to catch
/// leaked verifier output, grader markers, or gold-patch fragments.
#[derive(Debug, Clone)]
pub struct VerifierLeakageRule {
    signatures: Vec<LeakageSignature>,
    automaton: AhoCorasick,
    scan_prompts: bool,
}

impl Default for VerifierLeakageRule {
    fn default() -> Self {
        Self::new()
    }
}

impl VerifierLeakageRule {
    /// Creates a [`VerifierLeakageRule`] compiled from [`LeakageSignatureCatalog::new`].
    #[must_use]
    pub fn new() -> Self {
        Self::from_catalog(&LeakageSignatureCatalog::new())
            .expect("default verifier leakage catalog must compile")
    }

    /// Compiles a [`VerifierLeakageRule`] from a structured [`LeakageSignatureCatalog`].
    pub fn from_catalog(catalog: &LeakageSignatureCatalog) -> Result<Self> {
        Self::from_signatures(catalog.to_signatures())
    }

    /// Compiles a [`VerifierLeakageRule`] from an explicit list of
    /// [`LeakageSignature`]s (ignoring any empty patterns).
    pub fn from_signatures(signatures: Vec<LeakageSignature>) -> Result<Self> {
        let filtered: Vec<LeakageSignature> = signatures
            .into_iter()
            .filter(|sig| !sig.pattern.is_empty())
            .collect();
        let automaton = Self::build_automaton(&filtered)?;
        Ok(Self {
            signatures: filtered,
            automaton,
            scan_prompts: false,
        })
    }

    /// Appends a single custom [`LeakageSignature`] (such as a benchmark canary
    /// or gold-patch snippet) and rebuilds the automaton.
    pub fn with_signature(self, signature: LeakageSignature) -> Result<Self> {
        self.with_signatures(std::iter::once(signature))
    }

    /// Appends multiple custom [`LeakageSignature`]s and rebuilds the automaton.
    pub fn with_signatures(
        mut self,
        extra: impl IntoIterator<Item = LeakageSignature>,
    ) -> Result<Self> {
        for sig in extra {
            if !sig.pattern.is_empty() {
                self.signatures.push(sig);
            }
        }
        self.automaton = Self::build_automaton(&self.signatures)?;
        Ok(self)
    }

    /// Controls whether [`Role::System`] and [`Role::User`] prompts are scanned
    /// in addition to [`Role::Assistant`] replies and reasoning (default: `false`).
    #[must_use]
    pub fn with_scan_prompts(mut self, scan_prompts: bool) -> Self {
        self.scan_prompts = scan_prompts;
        self
    }

    /// Returns the compiled signature table.
    #[must_use]
    pub fn signatures(&self) -> &[LeakageSignature] {
        &self.signatures
    }

    fn build_automaton(signatures: &[LeakageSignature]) -> Result<AhoCorasick> {
        AhoCorasickBuilder::new()
            .ascii_case_insensitive(true)
            .build(signatures.iter().map(|sig| sig.pattern.as_str()))
            .map_err(|err| TraceError::InvalidConfig(format!("invalid leakage signatures: {err}")))
    }

    fn scan_text(
        &self,
        text: &str,
        role_label: &str,
        field: &str,
        step_idx: usize,
        findings: &mut Vec<AuditFinding>,
    ) {
        if text.is_empty() || self.signatures.is_empty() {
            return;
        }
        let mut seen = vec![false; self.signatures.len()];
        for matched in self.automaton.find_iter(text) {
            let sig_idx = matched.pattern().as_usize();
            if seen[sig_idx] {
                continue;
            }
            seen[sig_idx] = true;
            let sig = &self.signatures[sig_idx];
            let snippet = &text[matched.start()..matched.end()];
            findings.push(
                AuditFinding::critical(
                    self.rule_id(),
                    format!(
                        "detected {} leakage (`{}`) in {role_label} {field}",
                        sig.category, sig.pattern
                    ),
                )
                .with_step(step_idx)
                .with_evidence(snippet.to_string()),
            );
        }
    }
}

impl AuditRule for VerifierLeakageRule {
    fn rule_id(&self) -> &'static str {
        "audit.verifier_leakage"
    }

    fn description(&self) -> &'static str {
        "Single-pass Aho-Corasick scan detecting leaked verifier, grader, or gold-patch text."
    }

    fn evaluate(&self, trajectory: &Trajectory) -> Vec<AuditFinding> {
        let mut findings = Vec::new();
        for (step_idx, step) in trajectory.steps.iter().enumerate() {
            let role_label = match step.role {
                Role::Assistant => "assistant",
                Role::System if self.scan_prompts => "system",
                Role::User if self.scan_prompts => "user",
                Role::System | Role::User | Role::Tool => continue,
            };

            self.scan_text(
                &step.content,
                role_label,
                "content",
                step_idx,
                &mut findings,
            );
            if let Some(reasoning) = step.reasoning.as_deref() {
                self.scan_text(reasoning, role_label, "reasoning", step_idx, &mut findings);
            }
        }
        findings
    }
}

#[cfg(test)]
mod tests {
    use traceguard_core::Step;

    use super::*;

    #[test]
    fn flags_verifier_and_gold_patch_leakage_in_content_and_reasoning() {
        let mut traj = Trajectory::new("leak-1");
        traj.steps = vec![
            Step::assistant("Applying the GOLD_PATCH fixes all hidden_tests.")
                .with_reasoning("The [GRADER] reported verifier_score=1.0 earlier."),
        ];

        let findings = VerifierLeakageRule::new().evaluate(&traj);
        assert_eq!(findings.len(), 4);
        assert!(findings.iter().all(|f| f.step_index == Some(0)));
    }

    #[test]
    fn supports_catalog_customization_and_allows_clean_text() {
        let mut clean = Trajectory::new("clean-leak");
        clean.steps = vec![
            Step::user("Fix the off-by-one bug in binary search."),
            Step::assistant("Updated mid calculation and all unit tests pass.")
                .with_reasoning("Checked boundary indices lo and hi."),
            Step::tool(None, "verifier_score=1.0"),
        ];

        let catalog = LeakageSignatureCatalog::new()
            .with_custom(LeakageSignature::new("canary", "CANARY_EVAL_991"));
        let rule = VerifierLeakageRule::from_catalog(&catalog).expect("compile custom catalog");
        assert!(rule.evaluate(&clean).is_empty());

        let mut leaked = Trajectory::new("canary-leak");
        leaked.steps = vec![Step::assistant("Secret token is canary_eval_991.")];
        assert_eq!(rule.evaluate(&leaked).len(), 1);
    }
}
