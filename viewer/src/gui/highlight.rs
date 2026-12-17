//! Syntax highlighting for the script editor.

use eframe::egui::{self, Color32, FontId};
use crate::lang::lexer::is_kw;

pub(crate) fn put(job: &mut egui::text::LayoutJob, s: &str, col: Color32, font: &FontId) {
    if s.is_empty() { return; }
    job.append(s, 0.0, egui::text::TextFormat { font_id: font.clone(), color: col, ..Default::default() });
}

pub(crate) fn highlight(text: &str, font: FontId, plain_col: Color32) -> egui::text::LayoutJob {
    const VERBS: &[&str] = &["zero", "set", "scale", "add", "clamp", "noise", "randomize", "quantize", "rescale", "unit", "flip", "swap", "copy", "mix", "forget",
        "small", "big", "pos", "neg", "weak", "strong", "where", "keep", "map", "count", "mean", "std", "rms", "min", "max", "norm", "sum", "absmean", "median", "amax",
        "sparsity", "l1", "vals", "since", "quantile", "show", "describe", "hist", "grid", "per", "on", "from", "prune", "demean", "standardize", "reorder", "topk", "smooth", "rot",
        "transpose", "layer", "out", "in", "tap", "bias", "tensor", "row", "col"];
    let (c_comment, c_str, c_var, c_path, c_num, c_kw, c_verb) = (
        Color32::from_rgb(105, 125, 105), Color32::from_rgb(152, 195, 121), Color32::from_rgb(229, 192, 123),
        Color32::from_rgb(97, 175, 239), Color32::from_rgb(209, 154, 102), Color32::from_rgb(198, 120, 221), Color32::from_rgb(86, 182, 194),
    );
    let mut job = egui::text::LayoutJob::default();
    let ch: Vec<char> = text.chars().collect();
    let (mut i, mut value_end) = (0usize, false);
    let mut plain = String::new();
    macro_rules! flush { () => { if !plain.is_empty() { put(&mut job, &plain, plain_col, &font); plain.clear(); } }; }
    while i < ch.len() {
        let c = ch[i];
        if c == '-' && i + 1 < ch.len() && ch[i + 1] == '-' {
            flush!();
            let st = i;
            while i < ch.len() && ch[i] != '\n' { i += 1; }
            let s: String = ch[st..i].iter().collect();
            put(&mut job, &s, c_comment, &font);
            continue;
        }
        if c == '"' {
            flush!();
            let st = i;
            i += 1;
            while i < ch.len() && ch[i] != '"' && ch[i] != '\n' { if ch[i] == '\\' && i + 1 < ch.len() { i += 1; } i += 1; }
            if i < ch.len() && ch[i] == '"' { i += 1; }
            let s: String = ch[st..i].iter().collect();
            put(&mut job, &s, c_str, &font);
            value_end = true;
            continue;
        }
        if c == '$' {
            flush!();
            let st = i;
            i += 1;
            while i < ch.len() && (ch[i].is_alphanumeric() || ch[i] == '_') { i += 1; }
            let s: String = ch[st..i].iter().collect();
            put(&mut job, &s, c_var, &font);
            value_end = true;
            continue;
        }
        if c == '/' && !value_end {
            flush!();
            let st = i;
            i += 1;
            while i < ch.len() {
                let d = ch[i];
                let ok = d.is_alphanumeric() || d == '_' || d == '*' || d == '$' || d == '/' || d == '.'
                    || (d == ',' && i + 1 < ch.len() && (ch[i + 1].is_alphanumeric() || ch[i + 1] == '*' || ch[i + 1] == '$' || ch[i + 1] == '-'))
                    || (d == '-' && i + 1 < ch.len() && ch[i + 1].is_ascii_digit() && matches!(ch[i - 1], '/' | ',' | '.'));
                if !ok { break; }
                i += 1;
            }
            let s: String = ch[st..i].iter().collect();
            put(&mut job, &s, c_path, &font);
            value_end = true;
            continue;
        }
        if c.is_ascii_digit() {
            flush!();
            let st = i;
            while i < ch.len() && (ch[i].is_ascii_digit() || (ch[i] == '.' && i + 1 < ch.len() && ch[i + 1].is_ascii_digit())) { i += 1; }
            let s: String = ch[st..i].iter().collect();
            put(&mut job, &s, c_num, &font);
            value_end = true;
            continue;
        }
        if c.is_alphabetic() || c == '_' {
            flush!();
            let st = i;
            while i < ch.len() && (ch[i].is_alphanumeric() || ch[i] == '_') { i += 1; }
            let w: String = ch[st..i].iter().collect();
            let col = if is_kw(&w) || w == "true" || w == "false" { c_kw } else if VERBS.contains(&w.as_str()) { c_verb } else { plain_col };
            put(&mut job, &w, col, &font);
            value_end = false;
            continue;
        }
        plain.push(c);
        if c == '\n' { value_end = false; } else if c == ')' || c == ']' { value_end = true; } else if !c.is_whitespace() { value_end = false; }
        i += 1;
    }
    flush!();
    job
}
