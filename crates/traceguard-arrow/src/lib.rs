//! Zero-copy Apache Arrow v59 `RecordBatch` operators for `traceguard`
//! (with zero Parquet dependencies).
//!
//! All original columns are preserved zero-copy via `Arc::clone` while
//! lightweight audit and supervision-contract columns are appended.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub mod auditor;
pub(crate) mod columns;
pub mod loss_mask;
pub mod trajectory;

pub use auditor::RecordBatchAuditor;
pub use loss_mask::{LossMaskBatchAuditor, LossMaskBatchConfig};
pub use trajectory::{TrajectoryBatchAuditor, TrajectoryBatchConfig};
