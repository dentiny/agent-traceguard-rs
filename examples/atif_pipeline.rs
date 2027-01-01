//! End-to-end example running `AtifAdapter` -> `TraceGuardPipeline` over local
//! ATIF v1.8 rollout files (`.json` or `.jsonl`).
//!
//! Run with the bundled local ATIF dataset:
//!   cargo run --example atif_pipeline
//!
//! Or point at any local Harbor / Terminal-Bench ATIF `.json` or `.jsonl` file:
//!   cargo run --example atif_pipeline -- /path/to/trajectory.json

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use traceguard::{Result, Severity, TraceGuardPipeline, Trajectory};
use traceguard_adapter::{AtifAdapter, TrajectoryAdapter};

const DEFAULT_ATIF_PATH: &str = "examples/data/atif_rollouts.jsonl";

fn load_atif_trajectories(path: &Path) -> Result<Vec<Trajectory>> {
    let raw = fs::read_to_string(path)?;
    let adapter = AtifAdapter::new();
    let trimmed = raw.trim();

    if trimmed.is_empty() {
        return Ok(Vec::new());
    }

    // Support both a single pretty-printed ATIF `.json` file and `.jsonl` streams.
    if let Ok(single) = adapter.parse_json_str(trimmed) {
        return Ok(vec![single]);
    }

    let mut trajectories = Vec::new();
    for line in trimmed.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        trajectories.push(adapter.parse_json_str(line)?);
    }
    Ok(trajectories)
}

fn main() -> Result<()> {
    let path = env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_ATIF_PATH));

    let mut trajectories = load_atif_trajectories(&path)?;
    let before_chars: Vec<usize> = trajectories
        .iter()
        .map(|traj| traj.metrics().total_chars)
        .collect();

    let pipeline = TraceGuardPipeline::new();
    let (reports, summary) = pipeline.run_batch_with_summary(&mut trajectories)?;

    println!("=== TraceGuard ATIF Pipeline Example ===");
    println!("Input file : {}", path.display());
    println!("Trajectories: {}\n", trajectories.len());

    for ((traj, report), orig_chars) in trajectories
        .iter()
        .zip(reports.iter())
        .zip(before_chars.iter())
    {
        let status = if report.passed { "PASS" } else { "FAIL" };
        println!(
            "[{status}] {} (steps={}, chars={}->{}, stripped_verifier={})",
            report.trajectory_id,
            report.metrics.num_steps,
            orig_chars,
            traj.metrics().total_chars,
            report.metrics.stripped_verifier_fields,
        );

        for finding in &report.findings {
            let sev = match finding.severity {
                Severity::Critical => "CRITICAL",
                Severity::Warning => "WARNING ",
            };
            let step = finding
                .step_index
                .map_or_else(|| "-".to_string(), |idx| idx.to_string());
            println!(
                "    - [{sev}] {} (step {step}): {}",
                finding.rule_id, finding.message
            );
        }
    }

    println!("\n=== Pipeline Summary ===");
    println!(
        "Passed : {}/{} ({:.1}%)",
        summary.passed_trajectories,
        summary.total_trajectories,
        summary.pass_rate() * 100.0
    );
    println!("Failed : {}", summary.failed_trajectories);
    println!(
        "Findings: {} total ({} critical, {} warning)",
        summary.total_findings, summary.critical_findings, summary.warning_findings
    );
    println!(
        "Stripped verifier metadata fields: {}",
        summary.total_stripped_verifier_fields
    );
    println!("Findings by rule:");
    for (rule_id, count) in &summary.findings_by_rule {
        println!("  - {rule_id}: {count}");
    }

    Ok(())
}
