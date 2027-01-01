//! Object-safe Apache Arrow [`RecordBatch`] auditing operator trait.

use arrow_array::RecordBatch;
use traceguard_core::Result;

/// Object-safe, thread-safe Apache Arrow [`RecordBatch`] auditing operator.
///
/// Columnar engines (for example, Lance, DataFusion, Polars, or Ray Data
/// workers) can compose or dynamically dispatch operators via
/// `Box<dyn RecordBatchAuditor>` or `Arc<dyn RecordBatchAuditor>`.
pub trait RecordBatchAuditor: Send + Sync {
    /// Stable identifier of this Arrow operator (for example, `"arrow.loss_mask"`).
    fn operator_id(&self) -> &'static str;

    /// Audits one Arrow [`RecordBatch`] zero-copy, returning a new batch with
    /// all original columns preserved via `Arc::clone` and audit columns appended.
    fn audit_record_batch(&self, batch: &RecordBatch) -> Result<RecordBatch>;

    /// Audits a sequence of [`RecordBatch`]es in order.
    fn audit_record_batches(&self, batches: &[RecordBatch]) -> Result<Vec<RecordBatch>> {
        batches
            .iter()
            .map(|batch| self.audit_record_batch(batch))
            .collect()
    }
}
