//! Shared text-normalization utilities reused across denoise sanitizers.

/// Collapses contiguous ASCII digit runs into `'#'` (up to `max_chars` input
/// characters) and optionally collapses runs of whitespace into single spaces.
pub(crate) fn collapse_digits(input: &str, max_chars: usize, collapse_whitespace: bool) -> String {
    let mut out = String::with_capacity(input.len().min(max_chars));
    let mut prev_digit = false;
    let mut prev_space = false;

    for ch in input.chars().take(max_chars) {
        if ch.is_ascii_digit() {
            if !prev_digit {
                out.push('#');
                prev_digit = true;
            }
            prev_space = false;
        } else if collapse_whitespace && ch.is_whitespace() {
            if !prev_space && !out.is_empty() {
                out.push(' ');
                prev_space = true;
            }
            prev_digit = false;
        } else {
            out.push(ch);
            prev_digit = false;
            prev_space = false;
        }
    }

    if collapse_whitespace {
        out.trim().to_string()
    } else {
        out
    }
}
