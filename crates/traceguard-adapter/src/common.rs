//! Shared JSON extraction helpers reused across feature-gated format adapters.

use std::collections::BTreeMap;

use serde_json::{Map, Value};
use traceguard_core::Result;

/// Returns the first non-empty string value among `keys`, or `fallback`.
pub(crate) fn extract_id(obj: &Map<String, Value>, keys: &[&str], fallback: &str) -> String {
    for &key in keys {
        if let Some(id) = obj
            .get(key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return id.to_string();
        }
    }
    fallback.to_string()
}

/// Extracts tool function names from an array of tool schema entries (supporting
/// plain strings, `{ "name": ... }`, and OpenAI `{ "function": { "name": ... } }`).
pub(crate) fn extract_tool_names(tools: Option<&[Value]>) -> Vec<String> {
    let Some(tools) = tools else {
        return Vec::new();
    };
    let mut declared = Vec::with_capacity(tools.len());
    for entry in tools {
        let name = entry
            .as_str()
            .or_else(|| entry.get("name").and_then(Value::as_str))
            .or_else(|| {
                entry
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
            });
        if let Some(name) = name.map(str::trim).filter(|s| !s.is_empty()) {
            declared.push(name.to_string());
        }
    }
    declared
}

/// Merges nested metadata maps (for example, `["extra", "metadata"]`) and, when
/// `preserve_extra` is `true`, copies all top-level keys not in `skip_top_level`
/// so downstream `VerifierStripper` catches leaked keys fail-closed.
pub(crate) fn extract_metadata(
    obj: &Map<String, Value>,
    nested_map_keys: &[&str],
    skip_top_level: &[&str],
    preserve_extra: bool,
) -> BTreeMap<String, Value> {
    let mut metadata = BTreeMap::new();
    for &map_key in nested_map_keys {
        if let Some(map_obj) = obj.get(map_key).and_then(Value::as_object) {
            for (k, v) in map_obj {
                metadata.entry(k.clone()).or_insert_with(|| v.clone());
            }
        }
    }
    if preserve_extra {
        for (k, v) in obj {
            if skip_top_level.contains(&k.as_str()) {
                continue;
            }
            metadata.entry(k.clone()).or_insert_with(|| v.clone());
        }
    }
    metadata
}

/// Serializes tool arguments (JSON string or arbitrary JSON value) into a raw
/// JSON string, falling back to `empty_default` for missing/null arguments.
pub(crate) fn serialize_arguments(value: Option<&Value>, empty_default: &str) -> Result<String> {
    match value {
        None | Some(Value::Null) => Ok(empty_default.to_string()),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(other) => Ok(serde_json::to_string(other)?),
    }
}
