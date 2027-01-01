//! Zero-copy Apache Arrow v59 example auditing a real local Lance dataset with
//! `TrajectoryBatchAuditor` and `LossMaskBatchAuditor`.
//!
//! Run with the bundled ATIF v1.8 dataset (auto-materialized into a local
//! `.lance` dataset at `examples/data/atif_rollouts.lance`):
//!   cargo run -p traceguard-arrow --example lance_audit
//!
//! Or run directly against any existing local `.lance` dataset containing a
//! `trajectory_json` (`Utf8`/`LargeUtf8`/`Utf8View`) and/or `role_mask` +
//! `loss_mask` (`List<UInt8/Int8>`) columns:
//!   cargo run -p traceguard-arrow --example lance_audit -- /path/to/rollouts.lance

use std::env;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow_array::builder::{ListBuilder, UInt8Builder};
use arrow_array::{
    ArrayRef, BooleanArray, Float64Array, LargeStringArray, RecordBatch, RecordBatchIterator,
    StringArray, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema};
use futures::TryStreamExt;
use lance::dataset::{WriteMode, WriteParams};
use lance::Dataset;
use traceguard_adapter::{AtifAdapter, TrajectoryAdapter};
use traceguard_arrow::{
    LossMaskBatchAuditor, RecordBatchAuditor, TrajectoryBatchAuditor, TrajectoryBatchConfig,
};
use traceguard_core::{Role, Trajectory};

const DEFAULT_ATIF_JSONL: &str = "examples/data/atif_rollouts.jsonl";
const DEFAULT_INPUT_LANCE: &str = "examples/data/atif_rollouts.lance";
const DEFAULT_OUTPUT_LANCE: &str = "examples/data/atif_rollouts_audited.lance";

fn build_u8_list(rows: &[Vec<u8>]) -> ArrayRef {
    let mut builder = ListBuilder::new(UInt8Builder::new());
    for row in rows {
        builder.values().append_slice(row);
        builder.append(true);
    }
    Arc::new(builder.finish())
}

/// Synthesizes step-aligned `(role_mask, loss_mask)` byte slices from each
/// trajectory (injecting one intentional tool-leakage row on the last sample so
/// `LossMaskBatchAuditor` demonstrates catching a silent mask bug).
fn build_demo_masks(trajectories: &[Trajectory]) -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
    let mut role_rows = Vec::with_capacity(trajectories.len());
    let mut loss_rows = Vec::with_capacity(trajectories.len());

    for (idx, traj) in trajectories.iter().enumerate() {
        let mut roles = Vec::new();
        let mut loss = Vec::new();
        for step in &traj.steps {
            let role_code = step.role.as_u8();
            let supervised = u8::from(step.role == Role::Assistant);
            // Repeat 4 synthetic tokens per turn to mimic tokenized spans.
            for _ in 0..4 {
                roles.push(role_code);
                loss.push(supervised);
            }
        }
        // Ensure complete-sample EOS is an Assistant token unless deliberately broken.
        if roles.last() != Some(&Role::Assistant.as_u8()) {
            roles.push(Role::Assistant.as_u8());
            loss.push(1);
        }
        // Deliberately leak a Tool token into loss_mask on the final demo row.
        if idx + 1 == trajectories.len() {
            if let Some(tool_pos) = roles.iter().position(|&r| r == Role::Tool.as_u8()) {
                loss[tool_pos] = 1;
            }
        }
        role_rows.push(roles);
        loss_rows.push(loss);
    }

    (role_rows, loss_rows)
}

async fn materialize_local_lance_from_atif(
    atif_path: &Path,
    lance_uri: &str,
) -> std::result::Result<(), Box<dyn Error>> {
    let raw = fs::read_to_string(atif_path)?;
    let adapter = AtifAdapter::new();

    let mut trajectories = Vec::new();
    for line in raw.lines().map(str::trim).filter(|l| !l.is_empty()) {
        trajectories.push(adapter.parse_json_str(line)?);
    }

    let ids: Vec<&str> = trajectories.iter().map(|t| t.id.as_str()).collect();
    let json_rows: Vec<String> = trajectories
        .iter()
        .map(serde_json::to_string)
        .collect::<std::result::Result<_, _>>()?;
    let (role_rows, loss_rows) = build_demo_masks(&trajectories);

    let id_arr: ArrayRef = Arc::new(StringArray::from(ids));
    let traj_arr: ArrayRef = Arc::new(LargeStringArray::from_iter_values(
        json_rows.iter().map(String::as_str),
    ));
    let role_arr = build_u8_list(&role_rows);
    let loss_arr = build_u8_list(&loss_rows);

    let schema = Arc::new(Schema::new(vec![
        Field::new("session_id", DataType::Utf8, false),
        Field::new("trajectory_json", DataType::LargeUtf8, false),
        Field::new("role_mask", role_arr.data_type().clone(), false),
        Field::new("loss_mask", loss_arr.data_type().clone(), false),
    ]));
    let batch = RecordBatch::try_new(schema.clone(), vec![id_arr, traj_arr, role_arr, loss_arr])?;

    let reader = RecordBatchIterator::new(vec![Ok(batch)], schema);
    let params = WriteParams {
        mode: WriteMode::Overwrite,
        ..Default::default()
    };
    Dataset::write(reader, lance_uri, Some(params)).await?;
    Ok(())
}

#[tokio::main]
async fn main() -> std::result::Result<(), Box<dyn Error>> {
    let (input_uri, output_uri) = match env::args().nth(1) {
        Some(custom_path) => {
            let out = format!("{}_audited.lance", custom_path.trim_end_matches(".lance"));
            (custom_path, out)
        }
        None => {
            let atif_path = PathBuf::from(DEFAULT_ATIF_JSONL);
            materialize_local_lance_from_atif(&atif_path, DEFAULT_INPUT_LANCE).await?;
            (
                DEFAULT_INPUT_LANCE.to_string(),
                DEFAULT_OUTPUT_LANCE.to_string(),
            )
        }
    };

    println!("=== TraceGuard Arrow + Local Lance Dataset Example ===");
    println!("Input Lance URI : {input_uri}");

    let dataset = Dataset::open(&input_uri).await?;
    let total_rows = dataset.count_rows(None).await?;
    println!("Loaded Lance rows: {total_rows}\n");

    let traj_auditor = TrajectoryBatchAuditor::from_config(
        TrajectoryBatchConfig::new()
            .with_trajectory_col("trajectory_json")
            .with_cleaned_trajectory_col("cleaned_trajectory_json"),
    );
    let mask_auditor = LossMaskBatchAuditor::new();

    let mut stream = dataset.scan().try_into_stream().await?;
    let mut audited_batches = Vec::new();
    let mut batch_idx = 0usize;

    while let Some(batch) = stream.try_next().await? {
        let orig_col_count = batch.num_columns();
        let has_traj = batch.column_by_name("trajectory_json").is_some();
        let has_masks = batch.column_by_name("role_mask").is_some()
            && batch.column_by_name("loss_mask").is_some();

        let mut current = batch.clone();
        if has_traj {
            current = traj_auditor.audit_record_batch(&current)?;
        }
        if has_masks {
            current = mask_auditor.audit_record_batch(&current)?;
        }

        // Verify zero-copy Arc::clone invariant across every original column.
        for col_idx in 0..orig_col_count {
            assert!(
                Arc::ptr_eq(current.column(col_idx), batch.column(col_idx)),
                "original column {col_idx} must remain zero-copy via Arc::clone"
            );
        }

        println!(
            "Batch #{batch_idx}: {} rows, columns {} -> {} (all original columns zero-copy Arc::ptr_eq = true)",
            current.num_rows(),
            orig_col_count,
            current.num_columns()
        );

        let id_col = current
            .column_by_name("session_id")
            .and_then(|c| c.as_any().downcast_ref::<StringArray>());
        let traj_passed = current
            .column_by_name("traceguard_passed")
            .and_then(|c| c.as_any().downcast_ref::<BooleanArray>());
        let traj_crit = current
            .column_by_name("traceguard_critical_count")
            .and_then(|c| c.as_any().downcast_ref::<UInt64Array>());
        let mask_passed = current
            .column_by_name("loss_mask_passed")
            .and_then(|c| c.as_any().downcast_ref::<BooleanArray>());
        let loss_tokens = current
            .column_by_name("loss_tokens")
            .and_then(|c| c.as_any().downcast_ref::<UInt64Array>());
        let loss_density = current
            .column_by_name("loss_density")
            .and_then(|c| c.as_any().downcast_ref::<Float64Array>());

        for row in 0..current.num_rows() {
            let id = id_col.map_or("row", |a| a.value(row));
            let tp = traj_passed.map_or("-", |a| if a.value(row) { "PASS" } else { "FAIL" });
            let tc = traj_crit.map_or(0, |a| a.value(row));
            let mp = mask_passed.map_or("-", |a| if a.value(row) { "PASS" } else { "FAIL" });
            let lt = loss_tokens.map_or(0, |a| a.value(row));
            let ld = loss_density.map_or(0.0, |a| a.value(row));
            println!(
                "  - {id:<28} | traj={tp} (crit={tc}) | loss_mask={mp} (loss_tokens={lt}, density={ld:.2})"
            );
        }

        audited_batches.push(current);
        batch_idx += 1;
    }

    if let Some(first) = audited_batches.first() {
        let out_schema = first.schema();
        let reader = RecordBatchIterator::new(audited_batches.into_iter().map(Ok), out_schema);
        let params = WriteParams {
            mode: WriteMode::Overwrite,
            ..Default::default()
        };
        Dataset::write(reader, &output_uri, Some(params)).await?;
        println!("\nWrote audited Lance dataset to: {output_uri}");
    }

    Ok(())
}
