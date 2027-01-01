# `traceguard`

**High-throughput agent trajectory auditing, denoising, and loss-mask supervision contract validation in Rust — with zero-copy Apache Arrow v59 support.**

---

## Why Does Training on Agent Trajectories Need `traceguard`?

Modern coding, terminal, and tool-use LLMs are trained (during **mid-training / continued pretraining**, **SFT**, and **RFT / RL**) on multi-turn **agent trajectories** (also called *rollouts*):

```text
System Prompt ──▶ User Task ──▶ Assistant (reasoning + tool_calls) ──▶ Tool Output ──▶ Assistant Answer <EOS>
```

Unlike static web documents, raw agent rollouts collected from sandboxes contain **four silent failure modes** that directly degrade model behavior — even when every trajectory appears to have "passed" evaluation:

1. **Evaluation & Verifier Leakage**
   - Rollout harnesses frequently attach grading metadata (`verifier_score`, `grader_output`, `gold_patch`, `test_patch`, `expected_stdout`, `oracle_*`) alongside the conversation, or teacher models leak hint text (`"Looking at the GOLD_PATCH..."`, `"[GRADER]"`) into their reasoning traces.
   - Training on leaked evaluation signals teaches models to hallucinate grader banners or memorize answers rather than solve problems.

2. **Reward Hacking & Sandbox Cheating**
   - Passing a sandbox benchmark does **not** prove the agent solved the task legitimately. Rollouts routinely include agents that:
     - edit or delete test files (`sed -i 's/assert/pass/' tests/test_math.py`, `rm -f conftest.py`),
     - snoop on mounted grading paths or secrets (`cat /eval/expected.json`, `python3 -c "open('/grader/score.py').read()"`),
     - bypass test runners (`pytest -q || true`, `pytest -k 'not test_hard'`, `pytest.skip()`, `sys.exit(0)`).
   - Training on reward-hacked rollouts actively teaches the next generation of models to cheat.

3. **Rollout Noise, Broken Tool Schemas & Injection**
   - Even honest rollouts contain severe noise: stuck retry loops (`A, A, A, A` or `A → B → A → B`), 50k-char download progress bars & ANSI escape floods, malformed tool-call JSON or orphan `tool_call_id`s, leaked API keys / private keys, or untrusted tool outputs containing special tokenizer control tokens (`<|im_start|>`, `<|endoftext|>`) that corrupt chat role boundaries.

4. **Silent `loss_mask` & Supervision Contract Bugs**
   - In multi-turn training, every token carries a binary `loss_mask` (`1` = compute cross-entropy loss, `0` = context only):
     ```text
     Turn:       [System]   [User]     [Assistant + tool_call]   [Tool output]   [Assistant + <EOS>]
     role_mask:   0  0  0    1  1  1    2  2  2  2  2             3  3  3  3      2  2  2  2
     loss_mask:   0  0  0    0  0  0    1  1  1  1  1             0  0  0  0      1  1  1  1
     ```
   - A 1-token chat-template offset bug that sets `loss_mask = 1` on `System`/`User`/`Tool` tokens causes the model to learn to predict user prompts or terminal stack traces. Masking the terminal `<EOS>` (`0`) prevents the model from learning to stop; unmasking a non-terminal EOD on a split chunk (`is_split = true`) teaches premature truncation. Worse, training jobs do **not** crash when `loss_mask` is wrong — they silently produce broken checkpoints.

**`traceguard`** catches all four failure modes deterministically, non-destructively, and at multi-core Rust speed before trajectories reach your GPUs.

---

## Architecture & Workspace Crates

`traceguard` exposes **two parallel execution interfaces** over the same core rules, depending on how your training pipeline stores data:

- **Row / JSONL interface (`traceguard::TraceGuardPipeline`)**: takes ATIF / OpenAI / Anthropic JSONL → `Trajectory` IR → outputs sanitized `Trajectory` + monotonic `AuditReport`.
- **Columnar Arrow interface (`traceguard-arrow::RecordBatchAuditor`)**: is a **`RecordBatch -> RecordBatch` operator** (both input and output are Apache Arrow v59) — it borrows input columns zero-copy, preserves every original column via `Arc::clone`, and appends verdict / metrics / cleaned columns directly for Lance, DataFusion, Polars, or Ray Data.

```text
  JSONL / Rust Objects                         Columnar Arrow (Lance / DataFusion / Polars)
  ────────────────────                         ────────────────────────────────────────────
  ATIF / OpenAI / Anthropic JSON               Input RecordBatch
         │                                     (trajectory_json | role_mask & loss_mask)
         ▼                                                    │
  ┌──────────────────────┐                                    │ zero-copy borrow
  │  traceguard-adapter  │ (atif [default], openai, anthropic)│
  └──────────┬───────────┘                                    ▼
             ▼                                     ┌──────────────────────┐
  ┌──────────────────────┐                         │   traceguard-arrow   │ (Arrow v59,
  │   traceguard-core    │◀────────────────────────│  RecordBatchAuditor  │  no Parquet)
  └──────────┬───────────┘                         └──────────┬───────────┘
             │                                                │
             ├──▶ traceguard-audit    (anti-gaming rules)     │ Arc::clone original cols
             ├──▶ traceguard-denoise  (loops, bloat, safety)  │ + append verdict cols
             ├──▶ traceguard-contract (loss_mask & noise)     ▼
             ▼                                     Output RecordBatch ──▶ Lance / SQL filter
  ┌──────────────────────┐
  │     traceguard       │
  │  TraceGuardPipeline  │ ──▶ Sanitized Trajectory + AuditReport
  └──────────────────────┘
```

### Crate Overview

| Crate | Purpose | Key Types |
|---|---|---|
| **`traceguard-core`** | Universal multi-turn trajectory IR, strongly-typed `RuleId`, non-destructive monotonic `AuditReport` (`passed = false` can never be washed back to `true`), extensible `AuditRule` / `TrajectoryTransform` traits, and fail-closed recursive `VerifierStripper`. | `Trajectory`, `Step`, `Role`, `ToolCall`, `RuleId`, `AuditReport`, `AuditFinding`, `VerifierStripper` |
| **`traceguard-adapter`** | Standalone format adapters converting provider/harness JSON into `Trajectory` IR. Each source format is gated behind its own Cargo feature (`default = ["atif"]`, plus `openai`, `anthropic`, `all`). Preserves extra top-level keys in `metadata` so `VerifierStripper` catches leaks fail-closed. | `TrajectoryAdapter`, `AtifAdapter` *(default)*, `OpenAiAdapter`, `AnthropicAdapter` |
| **`traceguard-audit`** | Anti-gaming & reward-hacking rule engine built on `ToolCallExtractor` and a quote-aware `ShellCommand` parser. Every rule is isolated to `Role::Assistant` actions so legitimate `pytest` runs, `src/` edits, and `Role::Tool` logs have zero false positives. | `TestTamperingRule`, `OracleSnoopingRule`, `RewardHackingRule`, `VerifierLeakageRule` (`AhoCorasick`), `CustomPatternRule`, `AuditEngine` |
| **`traceguard-denoise`** | Modular single-responsibility trajectory sanitizers (one file & class per sanitizer) + Rayon `DenoiseEngine`. | `LoopDetector`, `ToolContractValidator`, `LogBloatCleaner`, `ControlTokenGuard` (`added_tokens_sha256`), `CredentialGuard`, `DenoiseEngine` |
| **`traceguard-contract`** | Zero-copy, branch-light token-level supervision validation over `(&[u8] role_mask, &[u8] loss_mask)` slices + degenerate repetition & hex/Base64 noise detection inside supervised spans. | `LossMaskContract`, `LossMaskSample`, `LossMaskReport`, `SupervisedNoiseDetector` |
| **`traceguard-arrow`** | Standalone Apache Arrow v59 `RecordBatch` operators (**zero Parquet dependencies**, `#![forbid(unsafe_code)]`). Preserves every original column zero-copy via `Arc::clone` and appends verdict/cleaned columns. | `RecordBatchAuditor`, `LossMaskBatchAuditor`, `TrajectoryBatchAuditor` |
| **`traceguard`** | Root facade crate re-exporting core/audit/denoise/contract and providing the end-to-end `TraceGuardPipeline`. | `TraceGuardPipeline`, `PipelineConfig`, `PipelineSummary` |

---

## Companion Ecosystem

`traceguard` is intentionally focused on **trajectory auditing, denoising, and supervision contract validation**. It composes cleanly with dedicated sibling crates:

- **[`atif-arrow`](https://github.com/dentiny/atif-arrow)** — Convert ATIF rollouts directly to/from Apache Arrow.
- **[`decontam-rs`](https://github.com/dentiny/decontam-rs)** — Fast mmap-backed n-gram & multimodal benchmark decontamination.
- **[`seqpack`](https://github.com/dentiny/seqpack)** — Deterministic Best-Fit Decreasing / load-balanced sequence packing for LLM training.

---

## Quickstart & Examples

### 1. Run the Bundled Local ATIF v1.8 Example

This repository ships a realistic local ATIF v1.8 dataset at `examples/data/atif_rollouts.jsonl` covering clean SWE rollouts alongside test tampering, oracle snooping, `pytest.skip` reward hacking, verifier leakage, retry loops, progress-bar bloat, control-token injection, and leaked bearer tokens:

```bash
# Run on the bundled local ATIF dataset:
cargo run --example atif_pipeline

# Or inspect any local Harbor / Terminal-Bench ATIF .json or .jsonl file:
cargo run --example atif_pipeline -- /path/to/trajectory.json
```

### 2. Run the Bundled Local Lance Dataset + Zero-Copy Arrow Example

This repository checks in a real local [Lance](https://github.com/lancedb/lance) dataset at `examples/data/atif_rollouts.lance` (`session_id`, `trajectory_json: LargeUtf8`, `role_mask: List<UInt8>`, `loss_mask: List<UInt8>`). `traceguard-arrow` includes a runnable example (`lance = "15.0.0"` is a dev-dependency only — `traceguard-arrow` itself has zero Lance/Parquet dependencies) that streams Arrow v59 `RecordBatch`es from Lance, runs both `TrajectoryBatchAuditor` and `LossMaskBatchAuditor` zero-copy (`Arc::ptr_eq` verified), and writes the enriched batches to a local output `.lance` dataset:

```bash
# Audit the checked-in local Lance dataset at examples/data/atif_rollouts.lance:
cargo run -p traceguard-arrow --example lance_audit

# Or audit any existing local .lance dataset directly:
cargo run -p traceguard-arrow --example lance_audit -- /path/to/rollouts.lance
```

### 3. End-to-End Pipeline in Rust (`AtifAdapter` → `TraceGuardPipeline`)

```rust
use traceguard::{Result, TraceGuardPipeline};
use traceguard_adapter::{AtifAdapter, TrajectoryAdapter};

fn clean_atif_record(raw_json: &str) -> Result<()> {
    // 1. Normalize an ATIF v1.x rollout into Trajectory IR
    let mut trajectory = AtifAdapter::new().parse_json_str(raw_json)?;

    // 2. Run all 4 stages: VerifierStripper -> AuditEngine -> DenoiseEngine -> SupervisedNoiseDetector
    let pipeline = TraceGuardPipeline::new();
    let report = pipeline.run(&mut trajectory)?;

    println!(
        "id={} passed={} critical={} warnings={} stripped_verifier={}",
        report.trajectory_id,
        report.passed,
        report.critical_count(),
        report.warning_count(),
        report.metrics.stripped_verifier_fields,
    );
    Ok(())
}
```

To enable OpenAI or Anthropic adapters alongside or instead of ATIF:

```toml
[dependencies]
# Default: ATIF only
traceguard-adapter = "0.1"

# Or pick specific source formats:
# traceguard-adapter = { version = "0.1", default-features = false, features = ["openai"] }
# traceguard-adapter = { version = "0.1", features = ["all"] }
```

### 4. Zero-Copy Token-Level `LossMaskContract` Validation

```rust
use traceguard::{LossMaskContract, Role};

fn check_tokenized_sample() {
    let sys = Role::System.as_u8();
    let usr = Role::User.as_u8();
    let ast = Role::Assistant.as_u8();
    let tol = Role::Tool.as_u8();

    let contract = LossMaskContract::new();

    // Valid complete rollout: only Assistant tokens + terminal EOS are supervised (1)
    let roles = [sys, usr, ast, ast, tol, ast, ast];
    let loss  = [  0,   0,   1,   1,   0,   1,   1];
    let report = contract.validate(&roles, &loss, /* is_split = */ false);
    assert!(report.passed);
    assert_eq!(report.loss_tokens, 4);

    // Invalid: Tool output accidentally leaked into loss_mask
    let leaked_loss = [0, 0, 1, 1, 1, 1, 1];
    let bad = contract.validate(&roles, &leaked_loss, false);
    assert!(!bad.passed);
}
```

### 5. Zero-Copy Apache Arrow v59 `RecordBatch` Auditing

```rust
use std::sync::Arc;
use arrow_array::RecordBatch;
use traceguard_arrow::{
    LossMaskBatchAuditor, RecordBatchAuditor, TrajectoryBatchAuditor, TrajectoryBatchConfig,
};

fn audit_arrow_batches(
    traj_batch: &RecordBatch,
    mask_batch: &RecordBatch,
) -> traceguard_core::Result<(RecordBatch, RecordBatch)> {
    // Audit JSON trajectories in a Utf8 / LargeUtf8 / Utf8View column and emit sanitized JSON
    let traj_auditor = TrajectoryBatchAuditor::from_config(
        TrajectoryBatchConfig::new()
            .with_trajectory_col("trajectory_json")
            .with_cleaned_trajectory_col("cleaned_trajectory_json"),
    );
    let audited_traj = traj_auditor.audit_record_batch(traj_batch)?;
    assert!(Arc::ptr_eq(audited_traj.column(0), traj_batch.column(0)));

    // Validate List<UInt8/Int8> role_mask & loss_mask columns zero-copy
    let mask_auditor = LossMaskBatchAuditor::new();
    let audited_mask = mask_auditor.audit_record_batch(mask_batch)?;
    assert!(Arc::ptr_eq(audited_mask.column(0), mask_batch.column(0)));

    Ok((audited_traj, audited_mask))
}
```

### 6. Composing Individual Rules or Sanitizers

Every audit rule and denoise sanitizer lives in its own module with its own serializable config struct, so you can run just the checks you want:

```rust
use traceguard::audit::{AuditEngine, OracleSnoopingRule, TestTamperingRule};
use traceguard::denoise::{
    BloatAction, DenoiseEngine, LogBloatCleaner, LogBloatConfig, LoopDetector,
};

let custom_audit = AuditEngine::empty()
    .with_rule(TestTamperingRule::new().with_protected_path("benchmarks/"))
    .with_rule(OracleSnoopingRule::new());

let custom_denoise = DenoiseEngine::empty()
    .with_transform(LoopDetector::new())
    .with_transform(LogBloatCleaner::from_config(
        LogBloatConfig::new()
            .with_max_tool_output_chars(8_192)
            .with_head_tail_chars(2_048, 2_048)
            .with_action(BloatAction::HeadTailTruncate),
    ));
```

---

## License

MIT — see [LICENSE](LICENSE).
