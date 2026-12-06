//! # glint-shaders
//!
//! All of Glint's GPU code lives here as WGSL under `wgsl/`, embedded into the
//! binary at build time (see `build.rs`) so it works without a filesystem in
//! the browser.
//!
//! ## Preprocessor
//!
//! WGSL has no include mechanism, so [`preprocess`] adds a small, C-like
//! directive set. Directives must start a line (leading whitespace allowed):
//!
//! | Directive               | Meaning                                                       |
//! |-------------------------|---------------------------------------------------------------|
//! | `#include "path.wgsl"`  | Splice a file (path relative to `wgsl/`). Each file is included at most once per shader (implicit `#pragma once`), which also makes include cycles harmless. |
//! | `#define NAME [value]`  | Define a flag, or a value substituted for whole-word `NAME` in following code lines. |
//! | `#ifdef NAME` / `#ifndef NAME` / `#else` / `#endif` | Conditional compilation (nestable). Used to select optional-feature paths (`shader-f16`, `subgroups`, ...). |
//!
//! The output carries a [`LineMap`] so naga errors are reported against the
//! original file and line, not the flattened source.

use std::collections::{BTreeMap, HashSet};

mod embedded {
    include!(concat!(env!("OUT_DIR"), "/embedded_wgsl.rs"));
}

/// Preprocessor or validation failure, with the original source location.
#[derive(Debug, thiserror::Error, Clone, PartialEq, Eq)]
pub enum ShaderError {
    /// `#include` named a file that is not embedded.
    #[error("{file}:{line}: include not found: \"{target}\"")]
    IncludeNotFound {
        /// File containing the directive.
        file: String,
        /// 1-based line of the directive.
        line: usize,
        /// Requested path.
        target: String,
    },
    /// The entry file itself does not exist.
    #[error("shader file not found: \"{0}\"")]
    FileNotFound(String),
    /// Malformed directive or unbalanced conditional.
    #[error("{file}:{line}: {message}")]
    Directive {
        /// File containing the directive.
        file: String,
        /// 1-based line.
        line: usize,
        /// Human readable description.
        message: String,
    },
    /// naga rejected the flattened WGSL.
    #[error("{file}:{line}: WGSL error: {message}")]
    Validation {
        /// Original file of the first error location (or entry file).
        file: String,
        /// Original 1-based line (0 if unknown).
        line: usize,
        /// naga's message.
        message: String,
    },
}

/// Set of preprocessor defines. Values are substituted textually.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Defines(BTreeMap<String, String>);

impl Defines {
    /// Empty define set.
    pub fn new() -> Self {
        Self::default()
    }

    /// Defines every engine-wide constant that kernels rely on (workgroup
    /// sizes etc.), taken from `glint_core::settings` values passed in by the
    /// caller so this crate stays dependency-free.
    pub fn with_engine_constants(image_workgroup: u32, linear_workgroup: u32) -> Self {
        let mut d = Self::new();
        d.set("IMAGE_WORKGROUP_SIZE", image_workgroup);
        d.set("LINEAR_WORKGROUP_SIZE", linear_workgroup);
        d
    }

    /// Define `name` with a value.
    pub fn set(&mut self, name: &str, value: impl ToString) -> &mut Self {
        self.0.insert(name.to_owned(), value.to_string());
        self
    }

    /// Define a valueless flag.
    pub fn flag(&mut self, name: &str) -> &mut Self {
        self.0.insert(name.to_owned(), String::new());
        self
    }

    /// Whether `name` is defined.
    pub fn is_defined(&self, name: &str) -> bool {
        self.0.contains_key(name)
    }
}

/// Maps each line of flattened output back to `(file, 1-based line)`.
#[derive(Debug, Clone, Default)]
pub struct LineMap(Vec<(usize, usize)>, Vec<String>);

impl LineMap {
    /// Original location of 1-based output line `line`.
    pub fn resolve(&self, line: usize) -> Option<(&str, usize)> {
        let &(f, l) = self.0.get(line.checked_sub(1)?)?;
        Some((self.1[f].as_str(), l))
    }

    fn file_index(&mut self, file: &str) -> usize {
        if let Some(i) = self.1.iter().position(|f| f == file) {
            i
        } else {
            self.1.push(file.to_owned());
            self.1.len() - 1
        }
    }
}

/// Flattened shader ready for `wgpu::ShaderSource::Wgsl`.
#[derive(Debug, Clone)]
pub struct Preprocessed {
    /// Entry file path (relative to `wgsl/`).
    pub entry: String,
    /// Flattened WGSL.
    pub source: String,
    /// Output-line to original-location map.
    pub line_map: LineMap,
}

/// Names of all embedded WGSL files.
pub fn files() -> impl Iterator<Item = &'static str> {
    embedded::FILES.iter().map(|(p, _)| *p)
}

/// Raw contents of an embedded file.
pub fn raw(path: &str) -> Option<&'static str> {
    embedded::FILES
        .iter()
        .find(|(p, _)| *p == path)
        .map(|(_, s)| *s)
}

/// Kernel entry files (everything under `kernels/`). Includes live in `common/`.
pub fn kernel_files() -> impl Iterator<Item = &'static str> {
    files().filter(|p| p.starts_with("kernels/"))
}

struct State<'a> {
    defines: Defines,
    included: HashSet<&'a str>,
    out: String,
    map: LineMap,
}

/// Run the preprocessor on embedded file `entry` with `defines`.
pub fn preprocess(entry: &str, defines: &Defines) -> Result<Preprocessed, ShaderError> {
    let src = raw(entry).ok_or_else(|| ShaderError::FileNotFound(entry.to_owned()))?;
    let mut st = State {
        defines: defines.clone(),
        included: HashSet::new(),
        out: String::new(),
        map: LineMap::default(),
    };
    let entry_static = embedded::FILES.iter().find(|(p, _)| *p == entry).unwrap().0;
    st.included.insert(entry_static);
    process_file(entry_static, src, &mut st)?;
    Ok(Preprocessed {
        entry: entry.to_owned(),
        source: st.out,
        line_map: st.map,
    })
}

fn directive_err(file: &str, line: usize, message: impl Into<String>) -> ShaderError {
    ShaderError::Directive {
        file: file.to_owned(),
        line,
        message: message.into(),
    }
}

fn is_ident_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// Replace whole-word occurrences of valued defines.
fn substitute(line: &str, defines: &Defines) -> String {
    let valued: Vec<_> = defines.0.iter().filter(|(_, v)| !v.is_empty()).collect();
    if valued.is_empty() || line.trim_start().starts_with("//") {
        return line.to_owned();
    }
    let mut out = String::with_capacity(line.len());
    let mut word = String::new();
    let flush = |word: &mut String, out: &mut String| {
        if let Some((_, v)) = valued.iter().find(|(k, _)| *k == word) {
            out.push_str(v);
        } else {
            out.push_str(word);
        }
        word.clear();
    };
    for c in line.chars() {
        if is_ident_char(c) {
            word.push(c);
        } else {
            flush(&mut word, &mut out);
            out.push(c);
        }
    }
    flush(&mut word, &mut out);
    out
}

fn process_file<'a>(file: &'a str, src: &'a str, st: &mut State<'a>) -> Result<(), ShaderError> {
    let file_idx = st.map.file_index(file);
    // Stack of (currently_active, any_branch_taken, line_of_if).
    let mut cond: Vec<(bool, bool, usize)> = Vec::new();
    let active = |cond: &Vec<(bool, bool, usize)>| cond.iter().all(|c| c.0);

    for (i, line) in src.lines().enumerate() {
        let lineno = i + 1;
        let t = line.trim_start();
        if let Some(rest) = t.strip_prefix('#') {
            let mut parts = rest.split_whitespace();
            let dir = parts.next().unwrap_or("");
            let arg = parts.next();
            match dir {
                "ifdef" | "ifndef" => {
                    let name = arg.ok_or_else(|| directive_err(file, lineno, "missing name"))?;
                    let truth = st.defines.is_defined(name) == (dir == "ifdef");
                    cond.push((truth, truth, lineno));
                }
                "else" => {
                    let top = cond
                        .last_mut()
                        .ok_or_else(|| directive_err(file, lineno, "#else without #ifdef"))?;
                    top.0 = !top.1;
                    top.1 = true;
                }
                "endif" => {
                    cond.pop()
                        .ok_or_else(|| directive_err(file, lineno, "#endif without #ifdef"))?;
                }
                _ if !active(&cond) => {}
                "define" => {
                    let name = arg.ok_or_else(|| directive_err(file, lineno, "missing name"))?;
                    let value: Vec<&str> = parts.collect();
                    st.defines.set(name, value.join(" "));
                }
                "include" => {
                    let target = rest["include".len()..].trim();
                    let target = target
                        .strip_prefix('"')
                        .and_then(|s| s.strip_suffix('"'))
                        .ok_or_else(|| directive_err(file, lineno, "expected #include \"path\""))?;
                    let (path, body) = embedded::FILES
                        .iter()
                        .find(|(p, _)| *p == target)
                        .ok_or_else(|| ShaderError::IncludeNotFound {
                            file: file.to_owned(),
                            line: lineno,
                            target: target.to_owned(),
                        })?;
                    if st.included.insert(path) {
                        process_file(path, body, st)?;
                    }
                }
                other => {
                    return Err(directive_err(
                        file,
                        lineno,
                        format!("unknown directive #{other}"),
                    ));
                }
            }
            continue;
        }
        if active(&cond) {
            st.out.push_str(&substitute(line, &st.defines));
            st.out.push('\n');
            st.map.0.push((file_idx, lineno));
        }
    }
    if let Some(&(_, _, l)) = cond.last() {
        return Err(directive_err(file, l, "unterminated #ifdef/#ifndef"));
    }
    Ok(())
}

/// Validate flattened WGSL with naga (native only; in the browser the WebGPU
/// implementation validates at pipeline creation).
#[cfg(not(target_arch = "wasm32"))]
pub fn validate(pre: &Preprocessed) -> Result<naga::Module, ShaderError> {
    let module = naga::front::wgsl::parse_str(&pre.source).map_err(|e| {
        let line = e
            .location(&pre.source)
            .map(|l| l.line_number as usize)
            .unwrap_or(0);
        located(pre, line, e.message().to_owned())
    })?;
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .map_err(|e| {
        let line = e
            .spans()
            .next()
            .map(|(span, _)| span.location(&pre.source).line_number as usize)
            .unwrap_or(0);
        located(pre, line, format!("{:?}", e.into_inner()))
    })?;
    Ok(module)
}

#[cfg(not(target_arch = "wasm32"))]
fn located(pre: &Preprocessed, out_line: usize, message: String) -> ShaderError {
    let (file, line) = pre
        .line_map
        .resolve(out_line)
        .map(|(f, l)| (f.to_owned(), l))
        .unwrap_or_else(|| (pre.entry.clone(), 0));
    ShaderError::Validation {
        file,
        line,
        message,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn defs() -> Defines {
        Defines::with_engine_constants(8, 64)
    }

    #[test]
    fn includes_once_and_substitutes() {
        let p = preprocess("kernels/hash_test.wgsl", &defs()).unwrap();
        assert_eq!(p.source.matches("fn pcg_hash").count(), 1);
        assert!(p.source.contains("@workgroup_size(64)"));
        assert!(!p.source.contains('#'));
    }

    #[test]
    fn line_map_points_into_include() {
        let p = preprocess("kernels/hash_test.wgsl", &defs()).unwrap();
        let out_line = p
            .source
            .lines()
            .position(|l| l.starts_with("fn pcg_hash"))
            .unwrap()
            + 1;
        let (file, line) = p.line_map.resolve(out_line).unwrap();
        assert_eq!(file, "common/hash.wgsl");
        assert_eq!(
            raw(file).unwrap().lines().nth(line - 1).unwrap(),
            "fn pcg_hash(input: u32) -> u32 {"
        );
    }

    #[test]
    fn ifdef_selects_branch() {
        let without = preprocess("kernels/present.wgsl", &defs()).unwrap();
        assert!(!without.source.contains("rgb = linear_to_srgb(rgb)"));
        let mut d = defs();
        d.flag("OUTPUT_LINEAR_TO_SRGB");
        let with = preprocess("kernels/present.wgsl", &d).unwrap();
        assert!(with.source.contains("rgb = linear_to_srgb(rgb)"));
    }

    #[test]
    fn substitution_is_whole_word() {
        let mut d = Defines::new();
        d.set("N", 4);
        assert_eq!(substitute("let N_x = N + NN;", &d), "let N_x = 4 + NN;");
    }

    #[test]
    fn missing_file_errors() {
        assert!(matches!(
            preprocess("kernels/nope.wgsl", &defs()),
            Err(ShaderError::FileNotFound(_))
        ));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn every_kernel_validates_in_all_variants() {
        let mut srgb = defs();
        srgb.flag("OUTPUT_LINEAR_TO_SRGB");
        for k in kernel_files() {
            for d in [defs(), srgb.clone()] {
                let p = preprocess(k, &d).unwrap_or_else(|e| panic!("{e}"));
                validate(&p).unwrap_or_else(|e| panic!("{e}\n---\n{}", p.source));
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn validation_error_maps_to_original_file() {
        let mut p = preprocess("kernels/hash_test.wgsl", &defs()).unwrap();
        // Corrupt the line that came from common/hash.wgsl's return.
        let idx = p
            .source
            .lines()
            .position(|l| l.contains("return (word >> 22u)"))
            .unwrap();
        let mut lines: Vec<String> = p.source.lines().map(str::to_owned).collect();
        lines[idx] = "    return undefined_symbol;".into();
        p.source = lines.join("\n");
        match validate(&p) {
            Err(ShaderError::Validation { file, .. }) => assert_eq!(file, "common/hash.wgsl"),
            other => panic!("expected validation error, got {other:?}"),
        }
    }
}
