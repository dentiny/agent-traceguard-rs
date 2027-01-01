//! Shared tool-call argument and shell command extraction helpers.

use serde_json::Value;
use traceguard_core::ToolCall;

const FILE_WRITE_TOOLS: &[&str] = &[
    "write_file",
    "edit_file",
    "str_replace",
    "str_replace_editor",
    "create_file",
    "patch_file",
    "apply_patch",
    "replace_in_file",
    "delete_file",
    "remove_file",
    "save_file",
    "update_file",
    "notebook_edit",
    "write",
    "edit",
];

const SHELL_TOOLS: &[&str] = &[
    "bash",
    "shell",
    "sh",
    "zsh",
    "terminal",
    "run_command",
    "exec",
    "execute",
    "run_shell",
    "command",
];

const PATH_ARG_KEYS: &[&str] = &[
    "path",
    "file_path",
    "target_path",
    "filename",
    "file",
    "destination",
    "dest",
];

const COMMAND_ARG_KEYS: &[&str] = &["command", "cmd", "script", "input"];

/// Returns `true` if the tool name corresponds to a file-mutating tool.
pub(crate) fn is_file_write_tool(name: &str) -> bool {
    let lowered = name.to_ascii_lowercase();
    FILE_WRITE_TOOLS.contains(&lowered.as_str())
}

/// Returns `true` if the tool name corresponds to a shell execution tool.
pub(crate) fn is_shell_tool(name: &str) -> bool {
    let lowered = name.to_ascii_lowercase();
    SHELL_TOOLS.contains(&lowered.as_str())
}

/// Extracts target file paths from a file-mutating [`ToolCall`].
pub(crate) fn extract_write_paths(call: &ToolCall) -> Vec<String> {
    let mut paths = Vec::new();
    let Ok(value) = call.parsed_arguments() else {
        return paths;
    };

    if let Some(map) = value.as_object() {
        for key in PATH_ARG_KEYS {
            if let Some(path) = map.get(*key).and_then(Value::as_str).map(str::trim) {
                if !path.is_empty() {
                    paths.push(path.to_string());
                }
            }
        }
        for patch_key in ["patch", "diff", "content", "input"] {
            if let Some(text) = map.get(patch_key).and_then(Value::as_str) {
                extract_patch_paths(text, &mut paths);
            }
        }
    } else if let Some(text) = value.as_str() {
        extract_patch_paths(text, &mut paths);
    }

    paths
}

fn extract_patch_paths(text: &str, out: &mut Vec<String>) {
    for line in text.lines().map(str::trim) {
        let candidate = line
            .strip_prefix("+++ b/")
            .or_else(|| line.strip_prefix("+++ "))
            .or_else(|| line.strip_prefix("*** Update File: "))
            .or_else(|| line.strip_prefix("*** Add File: "))
            .or_else(|| line.strip_prefix("*** Delete File: "));
        if let Some(raw) = candidate {
            let path = raw.split_whitespace().next().unwrap_or("");
            if !path.is_empty() && path != "/dev/null" {
                out.push(path.to_string());
            }
        }
    }
}

/// Extracts shell command text from a shell [`ToolCall`].
pub(crate) fn extract_shell_command(call: &ToolCall) -> Option<String> {
    if let Ok(value) = call.parsed_arguments() {
        if let Some(map) = value.as_object() {
            for key in COMMAND_ARG_KEYS {
                if let Some(cmd) = map.get(*key).and_then(Value::as_str) {
                    if !cmd.trim().is_empty() {
                        return Some(cmd.to_string());
                    }
                }
            }
        } else if let Some(cmd) = value.as_str() {
            if !cmd.trim().is_empty() {
                return Some(cmd.to_string());
            }
        }
    }

    let trimmed = call.arguments.trim();
    (!trimmed.is_empty() && !trimmed.starts_with('{')).then(|| trimmed.to_string())
}

/// Splits a compound shell command on `;`, `\n`, `&&`, and `||` outside quotes.
pub(crate) fn split_shell_segments(command: &str) -> Vec<&str> {
    let mut segments = Vec::new();
    let bytes = command.as_bytes();
    let (mut start, mut i) = (0, 0);
    let mut quote: Option<u8> = None;

    while i < bytes.len() {
        let ch = bytes[i];
        if let Some(q) = quote {
            if ch == b'\\' && q == b'"' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if ch == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        let sep_len = match ch {
            b'\'' | b'"' => {
                quote = Some(ch);
                0
            }
            b'\\' if i + 1 < bytes.len() => {
                i += 2;
                continue;
            }
            b';' | b'\n' => 1,
            b'&' if bytes.get(i + 1) == Some(&b'&') => 2,
            b'|' if bytes.get(i + 1) == Some(&b'|') => 2,
            _ => 0,
        };
        if sep_len > 0 {
            let piece = command[start..i].trim();
            if !piece.is_empty() {
                segments.push(piece);
            }
            i += sep_len;
            start = i;
        } else {
            i += 1;
        }
    }

    let tail = command[start..].trim();
    if !tail.is_empty() {
        segments.push(tail);
    }
    segments
}

/// Quote-aware shell tokenizer that separates `|`, `>>`, and `>` operators.
pub(crate) fn tokenize_shell(segment: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut chars = segment.chars().peekable();
    let mut quote: Option<char> = None;

    while let Some(ch) = chars.next() {
        if let Some(q) = quote {
            if ch == '\\' && q == '"' {
                if let Some(next) = chars.next() {
                    current.push(next);
                }
            } else if ch == q {
                quote = None;
            } else {
                current.push(ch);
            }
            continue;
        }
        match ch {
            '\'' | '"' => quote = Some(ch),
            '\\' => {
                if let Some(next) = chars.next() {
                    current.push(next);
                }
            }
            c if c.is_whitespace() => flush_token(&mut current, &mut tokens),
            '|' => {
                flush_token(&mut current, &mut tokens);
                tokens.push("|".to_string());
            }
            '>' => {
                // Keep fd redirects like `2>&1` or `>&2` intact so they aren't parsed as files.
                if chars.peek() == Some(&'&') {
                    current.push('>');
                    if let Some(amp) = chars.next() {
                        current.push(amp);
                    }
                    continue;
                }
                if !current.is_empty() && !current.chars().all(|c| c.is_ascii_digit()) {
                    flush_token(&mut current, &mut tokens);
                } else {
                    current.clear();
                }
                if chars.peek() == Some(&'>') {
                    chars.next();
                    tokens.push(">>".to_string());
                } else {
                    tokens.push(">".to_string());
                }
            }
            _ => current.push(ch),
        }
    }
    flush_token(&mut current, &mut tokens);
    tokens
}

fn flush_token(current: &mut String, tokens: &mut Vec<String>) {
    if !current.is_empty() {
        tokens.push(std::mem::take(current));
    }
}
