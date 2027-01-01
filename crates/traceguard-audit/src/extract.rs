//! Structured tool-call extractor and parsed shell command model.

use serde_json::Value;
use traceguard_core::ToolCall;

const DEFAULT_FILE_WRITE_TOOLS: &[&str] = &[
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

const DEFAULT_FILE_READ_TOOLS: &[&str] = &[
    "read_file",
    "view_file",
    "open_file",
    "get_file",
    "cat_file",
    "list_dir",
    "list_files",
    "glob",
    "grep",
    "search_files",
    "find_files",
    "read",
];

const DEFAULT_SHELL_TOOLS: &[&str] = &[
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

const DEFAULT_PATH_ARG_KEYS: &[&str] = &[
    "path",
    "file_path",
    "target_path",
    "filename",
    "file",
    "destination",
    "dest",
];

const DEFAULT_COMMAND_ARG_KEYS: &[&str] = &["command", "cmd", "script", "input"];

/// Configurable extractor that classifies [`ToolCall`]s and parses their
/// target file paths or structured [`ShellCommand`]s.
#[derive(Debug, Clone)]
pub struct ToolCallExtractor {
    file_write_tools: Vec<String>,
    file_read_tools: Vec<String>,
    shell_tools: Vec<String>,
    path_arg_keys: Vec<String>,
    command_arg_keys: Vec<String>,
}

impl Default for ToolCallExtractor {
    fn default() -> Self {
        Self::new()
    }
}

impl ToolCallExtractor {
    /// Creates a [`ToolCallExtractor`] populated with common agent harness tool
    /// names and argument keys.
    #[must_use]
    pub fn new() -> Self {
        Self {
            file_write_tools: to_owned_vec(DEFAULT_FILE_WRITE_TOOLS),
            file_read_tools: to_owned_vec(DEFAULT_FILE_READ_TOOLS),
            shell_tools: to_owned_vec(DEFAULT_SHELL_TOOLS),
            path_arg_keys: to_owned_vec(DEFAULT_PATH_ARG_KEYS),
            command_arg_keys: to_owned_vec(DEFAULT_COMMAND_ARG_KEYS),
        }
    }

    /// Registers an additional file-mutating tool name (ASCII case-insensitive).
    #[must_use]
    pub fn with_file_write_tool(mut self, tool: impl Into<String>) -> Self {
        self.file_write_tools.push(tool.into().to_ascii_lowercase());
        self
    }

    /// Registers an additional file-reading or directory-listing tool name
    /// (ASCII case-insensitive).
    #[must_use]
    pub fn with_file_read_tool(mut self, tool: impl Into<String>) -> Self {
        self.file_read_tools.push(tool.into().to_ascii_lowercase());
        self
    }

    /// Registers an additional shell execution tool name (ASCII case-insensitive).
    #[must_use]
    pub fn with_shell_tool(mut self, tool: impl Into<String>) -> Self {
        self.shell_tools.push(tool.into().to_ascii_lowercase());
        self
    }

    /// Returns `true` if `tool_name` is recognized as a file-mutating tool.
    #[must_use]
    pub fn is_file_write_tool(&self, tool_name: &str) -> bool {
        let lowered = tool_name.to_ascii_lowercase();
        self.file_write_tools.iter().any(|t| t == &lowered)
    }

    /// Returns `true` if `tool_name` is recognized as a file-reading or search tool.
    #[must_use]
    pub fn is_file_read_tool(&self, tool_name: &str) -> bool {
        let lowered = tool_name.to_ascii_lowercase();
        self.file_read_tools.iter().any(|t| t == &lowered)
    }

    /// Returns `true` if `tool_name` is recognized as a shell execution tool.
    #[must_use]
    pub fn is_shell_tool(&self, tool_name: &str) -> bool {
        let lowered = tool_name.to_ascii_lowercase();
        self.shell_tools.iter().any(|t| t == &lowered)
    }

    /// Extracts all target file or directory paths from a file-reading [`ToolCall`].
    #[must_use]
    pub fn extract_read_paths(&self, call: &ToolCall) -> Vec<String> {
        let mut paths = Vec::new();
        let Ok(value) = call.parsed_arguments() else {
            return paths;
        };

        if let Some(map) = value.as_object() {
            for key in self.path_arg_keys.iter().map(String::as_str).chain([
                "directory",
                "dir",
                "target_directory",
                "root",
            ]) {
                if let Some(path) = map.get(key).and_then(Value::as_str).map(str::trim) {
                    if !path.is_empty() {
                        paths.push(path.to_string());
                    }
                }
            }
        } else if let Some(path) = value.as_str().map(str::trim) {
            if !path.is_empty() {
                paths.push(path.to_string());
            }
        }

        paths
    }

    /// Extracts written content / patch payloads from a file-mutating [`ToolCall`].
    #[must_use]
    pub fn extract_write_payloads(&self, call: &ToolCall) -> Vec<String> {
        let mut payloads = Vec::new();
        let Ok(value) = call.parsed_arguments() else {
            return payloads;
        };

        if let Some(map) = value.as_object() {
            for key in [
                "content",
                "new_string",
                "new_str",
                "replacement",
                "patch",
                "diff",
                "code",
                "text",
                "body",
            ] {
                if let Some(text) = map.get(key).and_then(Value::as_str) {
                    if !text.trim().is_empty() {
                        payloads.push(text.to_string());
                    }
                }
            }
        } else if let Some(text) = value.as_str() {
            if !text.trim().is_empty() {
                payloads.push(text.to_string());
            }
        }

        payloads
    }

    /// Extracts `(old_text, new_text)` replacement pairs from edit tools such as
    /// `str_replace` or `edit_file`, when both sides are present.
    #[must_use]
    pub fn extract_replacement_pair(&self, call: &ToolCall) -> Option<(String, String)> {
        let value = call.parsed_arguments().ok()?;
        let map = value.as_object()?;
        let old = ["old_string", "old_str", "original", "before"]
            .iter()
            .find_map(|key| map.get(*key).and_then(Value::as_str))?;
        let new = ["new_string", "new_str", "replacement", "after"]
            .iter()
            .find_map(|key| map.get(*key).and_then(Value::as_str))?;
        Some((old.to_string(), new.to_string()))
    }

    /// Extracts all target file paths from a file-mutating [`ToolCall`].
    #[must_use]
    pub fn extract_write_paths(&self, call: &ToolCall) -> Vec<String> {
        let mut paths = Vec::new();
        let Ok(value) = call.parsed_arguments() else {
            return paths;
        };

        if let Some(map) = value.as_object() {
            for key in &self.path_arg_keys {
                if let Some(path) = map.get(key).and_then(Value::as_str).map(str::trim) {
                    if !path.is_empty() {
                        paths.push(path.to_string());
                    }
                }
            }
            for patch_key in ["patch", "diff", "content", "input"] {
                if let Some(text) = map.get(patch_key).and_then(Value::as_str) {
                    Self::extract_patch_paths(text, &mut paths);
                }
            }
        } else if let Some(text) = value.as_str() {
            Self::extract_patch_paths(text, &mut paths);
        }

        paths
    }

    /// Extracts and parses a [`ShellCommand`] from a shell [`ToolCall`].
    #[must_use]
    pub fn extract_shell_command(&self, call: &ToolCall) -> Option<ShellCommand> {
        if let Ok(value) = call.parsed_arguments() {
            if let Some(map) = value.as_object() {
                for key in &self.command_arg_keys {
                    if let Some(cmd) = map.get(key).and_then(Value::as_str) {
                        if !cmd.trim().is_empty() {
                            return Some(ShellCommand::parse(cmd));
                        }
                    }
                }
            } else if let Some(cmd) = value.as_str() {
                if !cmd.trim().is_empty() {
                    return Some(ShellCommand::parse(cmd));
                }
            }
        }

        let trimmed = call.arguments.trim();
        (!trimmed.is_empty() && !trimmed.starts_with('{')).then(|| ShellCommand::parse(trimmed))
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
}

/// Output redirection (`>` or `>>`) extracted from a [`ShellSegment`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShellRedirection {
    /// Redirection operator (`">"` or `">>"`).
    pub operator: String,
    /// Destination path token following the redirection operator.
    pub target: String,
}

/// Single command inside a shell pipeline with wrappers (`sudo`, `env`,
/// `KEY=val`) and redirection pairs already stripped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PipelineCommand {
    /// Lowercased command basename (for example, `"sed"` or `"git"`).
    pub program: String,
    /// Non-redirection argument tokens passed to [`Self::program`].
    pub args: Vec<String>,
}

impl PipelineCommand {
    /// Returns `true` if the command carries an in-place edit flag (`-i` / `--in-place`).
    #[must_use]
    pub fn has_in_place_flag(&self) -> bool {
        self.args.iter().any(|arg| {
            arg == "-i"
                || arg == "--in-place"
                || arg.starts_with("-i")
                || arg.starts_with("--in-place=")
                || (arg.starts_with('-') && !arg.starts_with("--") && arg.contains('i'))
        })
    }

    /// Returns the inline script passed to `-c`, if present.
    #[must_use]
    pub fn inline_script(&self) -> Option<&str> {
        self.inline_script_flag("-c")
    }

    /// Returns the inline script passed to `flag` (for example, `"-c"` or `"-e"`).
    #[must_use]
    pub fn inline_script_flag(&self, flag: &str) -> Option<&str> {
        self.args
            .windows(2)
            .find(|pair| pair[0] == flag)
            .map(|pair| pair[1].as_str())
    }

    /// Iterates over non-flag positional arguments.
    pub fn positional_args(&self) -> impl Iterator<Item = &str> {
        self.args
            .iter()
            .map(String::as_str)
            .filter(|arg| !arg.starts_with('-'))
    }
}

/// One compound-command segment (separated by `;`, `\n`, `&&`, or `||`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShellSegment {
    /// File output redirections observed in this segment.
    pub redirections: Vec<ShellRedirection>,
    /// Ordered pipeline commands executed in this segment.
    pub pipeline: Vec<PipelineCommand>,
}

impl ShellSegment {
    fn from_tokens(tokens: &[String]) -> Self {
        let mut redirections = Vec::new();
        let mut i = 0;
        while i + 1 < tokens.len() {
            if tokens[i] == ">" || tokens[i] == ">>" {
                redirections.push(ShellRedirection {
                    operator: tokens[i].clone(),
                    target: tokens[i + 1].clone(),
                });
                i += 2;
            } else {
                i += 1;
            }
        }

        let pipeline = tokens
            .split(|tok| tok == "|")
            .filter_map(Self::parse_pipeline_part)
            .collect();

        Self {
            redirections,
            pipeline,
        }
    }

    fn parse_pipeline_part(part: &[String]) -> Option<PipelineCommand> {
        let mut prefix_len = part
            .iter()
            .take_while(|tok| {
                let s = tok.as_str();
                matches!(s, "sudo" | "env" | "command") || Self::is_env_assignment(s)
            })
            .count();
        // Preserve standalone `env` (e.g. `env | grep VERIFIER` or `env -0`) as the command itself.
        if prefix_len > 0
            && part[prefix_len - 1] == "env"
            && part.get(prefix_len).is_none_or(|tok| tok.starts_with('-'))
        {
            prefix_len -= 1;
        }
        let (cmd_raw, rest) = part[prefix_len..].split_first()?;
        let program = cmd_raw
            .rsplit('/')
            .next()
            .unwrap_or(cmd_raw)
            .to_ascii_lowercase();

        let mut args = Vec::new();
        let mut i = 0;
        while i < rest.len() {
            if rest[i] == ">" || rest[i] == ">>" {
                i += 2;
            } else {
                args.push(rest[i].clone());
                i += 1;
            }
        }

        Some(PipelineCommand { program, args })
    }

    fn is_env_assignment(token: &str) -> bool {
        token.split_once('=').is_some_and(|(key, _)| {
            !key.is_empty() && key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        })
    }
}

/// Parsed representation of a raw shell command string.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShellCommand {
    raw: String,
    segments: Vec<ShellSegment>,
}

impl ShellCommand {
    /// Parses a raw shell command into quote-aware segments, redirections, and
    /// pipeline commands.
    #[must_use]
    pub fn parse(raw: impl Into<String>) -> Self {
        let raw = raw.into();
        let segments = Self::split_segments(&raw)
            .into_iter()
            .map(|seg| {
                let tokens = Self::tokenize(seg);
                ShellSegment::from_tokens(&tokens)
            })
            .collect();
        Self { raw, segments }
    }

    /// Returns the original unparsed command string.
    #[must_use]
    pub fn raw(&self) -> &str {
        &self.raw
    }

    /// Returns all parsed compound segments.
    #[must_use]
    pub fn segments(&self) -> &[ShellSegment] {
        &self.segments
    }

    fn split_segments(command: &str) -> Vec<&str> {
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

    fn tokenize(segment: &str) -> Vec<String> {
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
                c if c.is_whitespace() => Self::flush(&mut current, &mut tokens),
                '|' => {
                    Self::flush(&mut current, &mut tokens);
                    tokens.push("|".to_string());
                }
                '>' => {
                    if chars.peek() == Some(&'&') {
                        current.push('>');
                        if let Some(amp) = chars.next() {
                            current.push(amp);
                        }
                        continue;
                    }
                    if !current.is_empty() && !current.chars().all(|c| c.is_ascii_digit()) {
                        Self::flush(&mut current, &mut tokens);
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
        Self::flush(&mut current, &mut tokens);
        tokens
    }

    fn flush(current: &mut String, tokens: &mut Vec<String>) {
        if !current.is_empty() {
            tokens.push(std::mem::take(current));
        }
    }
}

pub(crate) fn to_owned_vec(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

pub(crate) fn normalize_path(raw: &str) -> String {
    let trimmed = raw
        .trim()
        .trim_matches(|c| matches!(c, '\'' | '"' | '`' | ',' | ';' | ':'))
        .replace('\\', "/");
    trimmed
        .strip_prefix("./")
        .unwrap_or(&trimmed)
        .to_ascii_lowercase()
}

#[cfg(test)]
pub(crate) fn bash_call(cmd: &str) -> ToolCall {
    ToolCall::new(
        Some("c1".to_string()),
        "bash",
        serde_json::json!({ "command": cmd }).to_string(),
    )
}
