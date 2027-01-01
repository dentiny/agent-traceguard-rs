//! Zero-copy Arrow column views and non-destructive `RecordBatch` column
//! appending helpers.

use std::borrow::Cow;
use std::sync::Arc;

use arrow_array::{
    Array, ArrayRef, BooleanArray, Int8Array, LargeListArray, LargeStringArray, ListArray,
    RecordBatch, StringArray, StringViewArray, UInt8Array,
};
use arrow_schema::{DataType, Field, Schema};
use traceguard_core::{Result, TraceError};

/// Zero-copy borrowed view over Arrow `Utf8`, `LargeUtf8`, or `Utf8View` columns.
pub(crate) enum StringColumnView<'a> {
    Utf8(&'a StringArray),
    LargeUtf8(&'a LargeStringArray),
    Utf8View(&'a StringViewArray),
}

impl<'a> StringColumnView<'a> {
    pub(crate) fn from_batch(batch: &'a RecordBatch, col_name: &str) -> Result<Self> {
        let col = batch.column_by_name(col_name).ok_or_else(|| {
            TraceError::InvalidConfig(format!("missing Arrow column {col_name:?}"))
        })?;
        match col.data_type() {
            DataType::Utf8 => Ok(Self::Utf8(
                col.as_any()
                    .downcast_ref::<StringArray>()
                    .expect("Utf8 downcast"),
            )),
            DataType::LargeUtf8 => Ok(Self::LargeUtf8(
                col.as_any()
                    .downcast_ref::<LargeStringArray>()
                    .expect("LargeUtf8 downcast"),
            )),
            DataType::Utf8View => Ok(Self::Utf8View(
                col.as_any()
                    .downcast_ref::<StringViewArray>()
                    .expect("Utf8View downcast"),
            )),
            other => Err(TraceError::InvalidConfig(format!(
                "column {col_name:?} must be Utf8, LargeUtf8, or Utf8View; got {other:?}"
            ))),
        }
    }

    #[inline]
    pub(crate) fn get(&self, row: usize) -> Option<&'a str> {
        match self {
            Self::Utf8(arr) => (!arr.is_null(row)).then(|| arr.value(row)),
            Self::LargeUtf8(arr) => (!arr.is_null(row)).then(|| arr.value(row)),
            Self::Utf8View(arr) => (!arr.is_null(row)).then(|| arr.value(row)),
        }
    }
}

/// Zero-copy borrowed view over Arrow `List(UInt8)` / `LargeList(UInt8)` columns
/// (with safe `Int8` fallback mapping negative values to `255` so contracts fail
/// closed).
pub(crate) enum U8ListColumnView<'a> {
    ListU8 {
        arr: &'a ListArray,
        values: &'a [u8],
    },
    LargeListU8 {
        arr: &'a LargeListArray,
        values: &'a [u8],
    },
    ListI8 {
        arr: &'a ListArray,
        values: &'a [i8],
    },
    LargeListI8 {
        arr: &'a LargeListArray,
        values: &'a [i8],
    },
}

impl<'a> U8ListColumnView<'a> {
    pub(crate) fn from_batch(batch: &'a RecordBatch, col_name: &str) -> Result<Self> {
        let col = batch.column_by_name(col_name).ok_or_else(|| {
            TraceError::InvalidConfig(format!("missing Arrow column {col_name:?}"))
        })?;

        if let Some(arr) = col.as_any().downcast_ref::<ListArray>() {
            if let Some(vals) = arr.values().as_any().downcast_ref::<UInt8Array>() {
                return Ok(Self::ListU8 {
                    arr,
                    values: vals.values(),
                });
            }
            if let Some(vals) = arr.values().as_any().downcast_ref::<Int8Array>() {
                return Ok(Self::ListI8 {
                    arr,
                    values: vals.values(),
                });
            }
            return Err(TraceError::InvalidConfig(format!(
                "column {col_name:?} child values must be UInt8 or Int8; got {:?}",
                arr.values().data_type()
            )));
        }

        if let Some(arr) = col.as_any().downcast_ref::<LargeListArray>() {
            if let Some(vals) = arr.values().as_any().downcast_ref::<UInt8Array>() {
                return Ok(Self::LargeListU8 {
                    arr,
                    values: vals.values(),
                });
            }
            if let Some(vals) = arr.values().as_any().downcast_ref::<Int8Array>() {
                return Ok(Self::LargeListI8 {
                    arr,
                    values: vals.values(),
                });
            }
            return Err(TraceError::InvalidConfig(format!(
                "column {col_name:?} child values must be UInt8 or Int8; got {:?}",
                arr.values().data_type()
            )));
        }

        Err(TraceError::InvalidConfig(format!(
            "column {col_name:?} must be List(UInt8/Int8) or LargeList(UInt8/Int8); got {:?}",
            col.data_type()
        )))
    }

    /// Returns a zero-copy borrowed `&[u8]` slice for `UInt8` list columns, or
    /// an owned converted buffer for `Int8` list columns (`None` for SQL NULLs).
    #[inline]
    pub(crate) fn get(&self, row: usize) -> Option<Cow<'a, [u8]>> {
        match self {
            Self::ListU8 { arr, values } => {
                if arr.is_null(row) {
                    return None;
                }
                let offsets = arr.value_offsets();
                Some(Cow::Borrowed(
                    &values[offsets[row] as usize..offsets[row + 1] as usize],
                ))
            }
            Self::LargeListU8 { arr, values } => {
                if arr.is_null(row) {
                    return None;
                }
                let offsets = arr.value_offsets();
                Some(Cow::Borrowed(
                    &values[offsets[row] as usize..offsets[row + 1] as usize],
                ))
            }
            Self::ListI8 { arr, values } => {
                if arr.is_null(row) {
                    return None;
                }
                let offsets = arr.value_offsets();
                let slice = &values[offsets[row] as usize..offsets[row + 1] as usize];
                Some(Cow::Owned(Self::i8_slice_to_u8(slice)))
            }
            Self::LargeListI8 { arr, values } => {
                if arr.is_null(row) {
                    return None;
                }
                let offsets = arr.value_offsets();
                let slice = &values[offsets[row] as usize..offsets[row + 1] as usize];
                Some(Cow::Owned(Self::i8_slice_to_u8(slice)))
            }
        }
    }

    fn i8_slice_to_u8(slice: &[i8]) -> Vec<u8> {
        slice
            .iter()
            .map(|&v| u8::try_from(v).unwrap_or(u8::MAX))
            .collect()
    }
}

/// Zero-copy borrowed view over an optional Arrow `Boolean` column.
pub(crate) struct BoolColumnView<'a> {
    arr: &'a BooleanArray,
}

impl<'a> BoolColumnView<'a> {
    pub(crate) fn from_batch(batch: &'a RecordBatch, col_name: &str) -> Result<Self> {
        let col = batch.column_by_name(col_name).ok_or_else(|| {
            TraceError::InvalidConfig(format!("missing Arrow column {col_name:?}"))
        })?;
        let arr = col.as_any().downcast_ref::<BooleanArray>().ok_or_else(|| {
            TraceError::InvalidConfig(format!(
                "column {col_name:?} must be Boolean; got {:?}",
                col.data_type()
            ))
        })?;
        Ok(Self { arr })
    }

    #[inline]
    pub(crate) fn get_or_false(&self, row: usize) -> bool {
        !self.arr.is_null(row) && self.arr.value(row)
    }
}

/// Appends new `(Field, ArrayRef)` pairs onto `batch` while preserving every
/// original column zero-copy via `Arc::clone`.
pub(crate) fn append_columns(
    batch: &RecordBatch,
    extra: Vec<(Field, ArrayRef)>,
) -> Result<RecordBatch> {
    let mut fields: Vec<Arc<Field>> = batch.schema().fields().iter().cloned().collect();
    let mut columns: Vec<ArrayRef> = batch.columns().to_vec();

    for (field, array) in extra {
        fields.push(Arc::new(field));
        columns.push(array);
    }

    let out_schema = Arc::new(Schema::new_with_metadata(
        fields,
        batch.schema().metadata().clone(),
    ));
    RecordBatch::try_new(out_schema, columns)
        .map_err(|err| TraceError::InvalidSchema(format!("failed to build Arrow batch: {err}")))
}

/// Serializes a slice of items into a compact JSON array string (avoiding
/// serializer overhead for the common empty-slice fast path).
pub(crate) fn serialize_json_array<T: serde::Serialize>(items: &[T]) -> String {
    if items.is_empty() {
        "[]".to_string()
    } else {
        serde_json::to_string(items).unwrap_or_else(|_| "[]".to_string())
    }
}
