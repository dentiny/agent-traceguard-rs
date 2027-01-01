//! Zero-copy Apache Arrow v59 example auditing a checked-in local Lance dataset
//! with `TrajectoryBatchAuditor` and `LossMaskBatchAuditor`.
//!
//! Run directly against the bundled local Lance dataset (`examples/data/atif_rollouts.lance`):
//!   cargo run -p traceguard-arrow --example lance_audit
//!
//! Or pass any local `.lance` dataset path containing `trajectory_json`
//! (`Utf8`/`LargeUtf8`/`Utf8View`) and/or `role_mask` + `loss_mask` (`List<UInt8/Int8>`):
//!   cargo run -p traceguard-arrow --example lance_audit -- /path/to/rollouts.lance

use std::env;
use std::error::Error;
use std::sync::Arc;

use arrow_array::{BooleanArray, Float64Array, RecordBatchIterator, StringArray, UInt64Array};
use futures::TryStreamExt;
use lance::dataset::{WriteMode, WriteParams};
use lance::Dataset;
use traceguard_arrow::{
    LossMaskBatchAuditor, RecordBatchAuditor, TrajectoryBatchAuditor, TrajectoryBatchConfig,
};

const DEFAULT_INPUT_LANCE: &str = "examples/data/atif_rollouts.lance";
const DEFAULT_OUTPUT_LANCE: &str = "examples/data/atif_rollouts_audited.lance";

#[tokio::main]
async fn main() -> std::result::Result<(), Box<dyn Error>> {
    let (input_uri, output_uri) = match env::args().nth(1) {
        Some(custom_path) => {
            let out = format!("{}_audited.lance", custom_path.trim_end_matches(".lance"));
            (custom_path, out)
        }
        None => (
            DEFAULT_INPUT_LANCE.to_string(),
            DEFAULT_OUTPUT_LANCE.to_string(),
        ),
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
