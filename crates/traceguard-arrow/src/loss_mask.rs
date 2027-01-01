//! Zero-copy Apache Arrow `RecordBatch` adapter for [`LossMaskContract`].

use std::sync::Arc;

use arrow_array::{ArrayRef, BooleanArray, Float64Array, RecordBatch, StringArray, UInt64Array};
use arrow_schema::{DataType, Field};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use traceguard_contract::{LossMaskConfig, LossMaskContract, LossMaskReport, LossMaskViolation};
use traceguard_core::Result;

use crate::auditor::RecordBatchAuditor;
use crate::columns::{append_columns, BoolColumnView, U8ListColumnView};

/// Column-name and contract configuration for [`LossMaskBatchAuditor`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LossMaskBatchConfig {
    /// Input `List<UInt8/Int8>` or `LargeList<UInt8/Int8>` role-mask column name
    /// (default: `"role_mask"`).
    pub role_mask_col: String,
    /// Input `List<UInt8/Int8>` or `LargeList<UInt8/Int8>` loss-mask column name
    /// (default: `"loss_mask"`).
    pub loss_mask_col: String,
    /// Optional input `Boolean` column marking intermediate split chunks
    /// (default: `None`, treating all rows as `is_split = false`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_split_col: Option<String>,
    /// Appended output `Boolean` column indicating contract pass/fail
    /// (default: `"loss_mask_passed"`).
    pub passed_col: String,
    /// Appended output `UInt64` column with supervised token count
    /// (default: `"loss_tokens"`).
    pub loss_tokens_col: String,
    /// Appended output `Float64` column with `loss_tokens / total_tokens`
    /// (default: `"loss_density"`).
    pub loss_density_col: String,
    /// Appended output `Utf8` JSON array of [`LossMaskViolation`]s
    /// (default: `"loss_mask_errors"`).
    pub errors_col: String,
    /// Underlying [`LossMaskConfig`] contract policy.
    #[serde(default)]
    pub contract: LossMaskConfig,
}

impl Default for LossMaskBatchConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl LossMaskBatchConfig {
    /// Creates a [`LossMaskBatchConfig`] with standard column names and default
    /// [`LossMaskConfig`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            role_mask_col: "role_mask".to_string(),
            loss_mask_col: "loss_mask".to_string(),
            is_split_col: None,
            passed_col: "loss_mask_passed".to_string(),
            loss_tokens_col: "loss_tokens".to_string(),
            loss_density_col: "loss_density".to_string(),
            errors_col: "loss_mask_errors".to_string(),
            contract: LossMaskConfig::new(),
        }
    }

    /// Sets the input `role_mask` column name.
    #[must_use]
    pub fn with_role_mask_col(mut self, name: impl Into<String>) -> Self {
        self.role_mask_col = name.into();
        self
    }

    /// Sets the input `loss_mask` column name.
    #[must_use]
    pub fn with_loss_mask_col(mut self, name: impl Into<String>) -> Self {
        self.loss_mask_col = name.into();
        self
    }

    /// Sets an optional input `Boolean` `is_split` column name.
    #[must_use]
    pub fn with_is_split_col(mut self, name: impl Into<String>) -> Self {
        self.is_split_col = Some(name.into());
        self
    }

    /// Replaces the underlying [`LossMaskConfig`].
    #[must_use]
    pub fn with_contract(mut self, contract: LossMaskConfig) -> Self {
        self.contract = contract;
        self
    }
}

/// Zero-copy [`RecordBatchAuditor`] running [`LossMaskContract`] in parallel
/// across Arrow `List<UInt8/Int8>` rows while preserving all original columns
/// via `Arc::clone`.
#[derive(Debug, Clone)]
pub struct LossMaskBatchAuditor {
    config: LossMaskBatchConfig,
    contract: LossMaskContract,
}

impl Default for LossMaskBatchAuditor {
    fn default() -> Self {
        Self::new()
    }
}

impl LossMaskBatchAuditor {
    /// Creates a [`LossMaskBatchAuditor`] with [`LossMaskBatchConfig::new`].
    #[must_use]
    pub fn new() -> Self {
        Self::from_config(LossMaskBatchConfig::new())
    }

    /// Creates a [`LossMaskBatchAuditor`] from an explicit [`LossMaskBatchConfig`].
    #[must_use]
    pub fn from_config(config: LossMaskBatchConfig) -> Self {
        let contract = LossMaskContract::from_config(config.contract);
        Self { config, contract }
    }

    /// Returns the active [`LossMaskBatchConfig`].
    #[must_use]
    pub fn config(&self) -> &LossMaskBatchConfig {
        &self.config
    }

    fn validate_row(
        &self,
        role_view: &U8ListColumnView<'_>,
        loss_view: &U8ListColumnView<'_>,
        split_view: Option<&BoolColumnView<'_>>,
        row: usize,
    ) -> LossMaskReport {
        let is_split = split_view.is_some_and(|view| view.get_or_false(row));
        match (role_view.get(row), loss_view.get(row)) {
            (Some(roles), Some(loss)) => self.contract.validate(&roles, &loss, is_split),
            _ => LossMaskReport {
                passed: false,
                total_tokens: 0,
                loss_tokens: 0,
                loss_density: 0.0,
                errors: vec![LossMaskViolation::EmptySequence],
            },
        }
    }
}

impl RecordBatchAuditor for LossMaskBatchAuditor {
    fn operator_id(&self) -> &'static str {
        "arrow.loss_mask"
    }

    fn audit_record_batch(&self, batch: &RecordBatch) -> Result<RecordBatch> {
        let role_view = U8ListColumnView::from_batch(batch, &self.config.role_mask_col)?;
        let loss_view = U8ListColumnView::from_batch(batch, &self.config.loss_mask_col)?;
        let split_view = match self.config.is_split_col.as_deref() {
            Some(col_name) => Some(BoolColumnView::from_batch(batch, col_name)?),
            None => None,
        };

        let num_rows = batch.num_rows();
        let reports: Vec<LossMaskReport> = (0..num_rows)
            .into_par_iter()
            .map(|row| self.validate_row(&role_view, &loss_view, split_view.as_ref(), row))
            .collect();

        let passed_arr: ArrayRef = Arc::new(BooleanArray::from_iter(
            reports.iter().map(|r| Some(r.passed)),
        ));
        let loss_tokens_arr: ArrayRef = Arc::new(UInt64Array::from_iter_values(
            reports.iter().map(|r| r.loss_tokens as u64),
        ));
        let loss_density_arr: ArrayRef = Arc::new(Float64Array::from_iter_values(
            reports.iter().map(|r| r.loss_density),
        ));
        let error_strings: Vec<String> = reports
            .iter()
            .map(|r| {
                if r.errors.is_empty() {
                    "[]".to_string()
                } else {
                    serde_json::to_string(&r.errors).unwrap_or_else(|_| "[]".to_string())
                }
            })
            .collect();
        let errors_arr: ArrayRef = Arc::new(StringArray::from_iter_values(
            error_strings.iter().map(String::as_str),
        ));

        append_columns(
            batch,
            vec![
                (
                    Field::new(&self.config.passed_col, DataType::Boolean, false),
                    passed_arr,
                ),
                (
                    Field::new(&self.config.loss_tokens_col, DataType::UInt64, false),
                    loss_tokens_arr,
                ),
                (
                    Field::new(&self.config.loss_density_col, DataType::Float64, false),
                    loss_density_arr,
                ),
                (
                    Field::new(&self.config.errors_col, DataType::Utf8, false),
                    errors_arr,
                ),
            ],
        )
    }
}

#[cfg(test)]
mod tests {
    use arrow_array::builder::{ListBuilder, UInt8Builder};
    use arrow_schema::Schema;
    use traceguard_core::Role;

    use super::*;

    fn build_u8_list(rows: &[Option<&[u8]>]) -> ArrayRef {
        let mut builder = ListBuilder::new(UInt8Builder::new());
        for row in rows {
            match row {
                Some(vals) => {
                    builder.values().append_slice(vals);
                    builder.append(true);
                }
                None => builder.append(false),
            }
        }
        Arc::new(builder.finish())
    }

    #[test]
    fn audits_loss_mask_batch_zero_copy_and_preserves_arc_pointers() {
        let usr = Role::User.as_u8();
        let ast = Role::Assistant.as_u8();
        let tol = Role::Tool.as_u8();

        let role_arr = build_u8_list(&[
            Some(&[usr, ast, tol, ast]),
            Some(&[usr, ast, tol, ast]),
            None,
        ]);
        let loss_arr = build_u8_list(&[
            Some(&[0, 1, 0, 1]), // valid
            Some(&[0, 1, 1, 1]), // tool leakage
            Some(&[0, 1]),       // null role_mask -> fail closed
        ]);

        let schema = Arc::new(Schema::new(vec![
            Field::new("role_mask", role_arr.data_type().clone(), true),
            Field::new("loss_mask", loss_arr.data_type().clone(), true),
        ]));
        let batch = RecordBatch::try_new(schema, vec![role_arr, loss_arr]).expect("build batch");

        let auditor: Box<dyn RecordBatchAuditor> = Box::new(LossMaskBatchAuditor::new());
        let out = auditor.audit_record_batch(&batch).expect("audit batch");

        // Zero-copy original column preservation invariant.
        assert!(Arc::ptr_eq(out.column(0), batch.column(0)));
        assert!(Arc::ptr_eq(out.column(1), batch.column(1)));

        let passed = out
            .column_by_name("loss_mask_passed")
            .unwrap()
            .as_any()
            .downcast_ref::<BooleanArray>()
            .unwrap();
        assert!(passed.value(0));
        assert!(!passed.value(1));
        assert!(!passed.value(2));

        let errors = out
            .column_by_name("loss_mask_errors")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert_eq!(errors.value(0), "[]");
        assert!(errors.value(1).contains("prompt_or_tool_leakage"));
        assert!(errors.value(2).contains("empty_sequence"));
    }
}
