//! Offline diagnostic for the "named symbol not found" class of ZLUDA failures.
//!
//! ZLUDA parses a PTX module with `parse_module_unchecked` in release builds and
//! *skips* top-level directives (`.entry` / `.func` / `.global` / ...) that fail
//! to parse, counting them in `Module::invalid_directives`.  A kernel that uses a
//! construct the parser does not know therefore silently disappears from the
//! translated ELF; cudart then reports `CUDA_ERROR_NOT_FOUND` (500, "named symbol
//! not found") when it resolves the kernel, with no hint about which kernel or
//! which instruction is at fault.
//!
//! This tool mirrors that behaviour exactly: it splits a PTX dump into top-level
//! directives, parses each one on its own with `parse_module_unchecked`, and
//! reports the directives that vanish (DROPPED).  It also runs the strict
//! `parse_module_checked` parser to surface constructs that parse but produce
//! diagnostics, i.e. code that is silently mis-translated rather than dropped.
//!
//! Usage: cargo run -p ptx_parser --release --example ptx_lint -- <dump.ptx> [name-filter]

use std::fmt::Write as _;

const HEADER: &str = ".version 9.2\n.target sm_86\n.address_size 64\n";

/// Top-level PTX directives that can start at column 0 of a module.
/// `.param` / `.reg` / `.shared` inside an `.entry` are printed at column 0 by
/// cuobjdump as well, but they are part of the enclosing directive, not starts.
const DIRECTIVE_STARTS: &[&str] = &[
    ".entry",
    ".func",
    ".visible",
    ".weak",
    ".extern .func",
    ".global",
    ".const",
    ".alias",
    ".module",
];

fn is_directive_start(line: &str) -> bool {
    DIRECTIVE_STARTS.iter().any(|p| {
        if !line.starts_with(p) {
            return false;
        }
        match line.as_bytes().get(p.len()) {
            None => true,
            Some(b) => !b.is_ascii_alphanumeric() && *b != b'_',
        }
    })
}

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("usage: ptx_lint <ptx file> [name-filter]");
    let filter = args.next();

    // cuobjdump writes raw bytes for non-ASCII string literals, so lossy-decode.
    let bytes = std::fs::read(&path).expect("read ptx file");
    let text = String::from_utf8_lossy(&bytes).into_owned();
    let lines: Vec<&str> = text.lines().collect();

    // Group the file into per-stage blocks: cuobjdump writes one "Fatbin ptx
    // code:" banner per embedded PTX blob, and each blob is one ZLUDA module.
    let mut chunks: Vec<(usize, String)> = Vec::new();
    let mut current: Option<(usize, String)> = None;
    for (idx, line) in lines.iter().enumerate() {
        if is_directive_start(line) {
            if let Some(c) = current.take() {
                chunks.push(c);
            }
            current = Some((idx + 1, String::new()));
        }
        if let Some((_, buf)) = current.as_mut() {
            buf.push_str(line);
            buf.push('\n');
        }
    }
    if let Some(c) = current.take() {
        chunks.push(c);
    }

    let mut total = 0usize;
    let mut dropped = 0usize;
    let mut noisy = 0usize;
    let mut report = String::new();

    // Module-level declarations (extern functions, globals, shared) must be in
    // scope when a kernel body is parsed, otherwise a call to `vprintf` or to a
    // module helper looks undefined and produces a false positive.
    let preamble: String = chunks
        .iter()
        .filter(|(_, c)| !c.starts_with(".entry"))
        .map(|(_, c)| c.as_str())
        .collect::<String>();

    let preamble_count = ptx_parser::parse_module_unchecked(&format!("{}{}", HEADER, preamble))
        .directives
        .len();

    for (line_no, chunk) in &chunks {
        let head = chunk.lines().next().unwrap_or("").trim();
        let name = head
            .split(['(', ' ', '\t'])
            .nth(1)
            .unwrap_or(head)
            .to_string();
        total += 1;
        if let Some(f) = filter.as_deref() {
            if !name.contains(f) {
                continue;
            }
        }

        let full = format!("{}{}{}", HEADER, preamble, chunk);
        // Production behaviour: release builds use parse_module_unchecked, which
        // skips a directive it cannot parse and only bumps invalid_directives.
        let lenient = ptx_parser::parse_module_unchecked(&full);
        if lenient.directives.len() <= preamble_count {
            dropped += 1;
            let _ = writeln!(report, "line {}: DROPPED {}", line_no, name);
            for e in ptx_parser::parse_for_errors(&full).iter().take(4) {
                let _ = writeln!(report, "    {}", format_error(e));
            }
            continue;
        }
        // Strict parse: catches constructs that parse but emit diagnostics.
        if let Err(errors) = ptx_parser::parse_module_checked(&full) {
            noisy += 1;
            let _ = writeln!(report, "line {}: PARSE-DIAGNOSTICS {}", line_no, name);
            for e in errors.iter().take(4) {
                let _ = writeln!(report, "    {}", format_error(e));
            }
        }
    }

    print!("{}", report);
    eprintln!(
        "ptx_lint: {} directives, {} dropped (missing from the module at run time), {} parse-with-diagnostics",
        total, dropped, noisy
    );
}

fn format_error(e: &ptx_parser::PtxError<'_>) -> String {
    let display = format!("{}", e);
    if display.trim().is_empty() {
        format!("{:?}", e)
    } else {
        display
    }
}
