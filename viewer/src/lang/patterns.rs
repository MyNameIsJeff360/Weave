//! Tensor-name patterns for `tensor "glob"`: wildcards, alternatives, numeric ranges and the `/` hierarchy.

use crate::model::Span;

/// Expands `(a|b|c)` groups and `(0..31)` / `(0..2,5)` numeric ranges into plain patterns.
pub(crate) fn glob_expand(p: &str) -> Vec<String> {
    let cs: Vec<char> = p.chars().collect();
    let Some(open) = cs.iter().position(|&c| c == '(') else { return vec![p.to_string()] };
    let Some(rel) = cs[open..].iter().position(|&c| c == ')') else { return vec![p.to_string()] };
    let close = open + rel;
    let pre: String = cs[..open].iter().collect();
    let body: String = cs[open + 1..close].iter().collect();
    let post: String = cs[close + 1..].iter().collect();
    let mut alts: Vec<String> = vec![];
    for part in body.split(|c| c == '|' || c == ',') {
        let part = part.trim();
        match part.split_once("..") {
            Some((a, b)) if a.trim().parse::<i64>().is_ok() && b.trim().parse::<i64>().is_ok() => {
                let (a, b) = (a.trim().parse::<i64>().unwrap(), b.trim().parse::<i64>().unwrap());
                if a <= b && b - a < 100_000 { for k in a..=b { alts.push(k.to_string()); } }
            }
            _ => alts.push(part.to_string()),
        }
    }
    let mut out = vec![];
    for a in alts { out.extend(glob_expand(&format!("{pre}{a}{post}"))); }
    out
}

/// `*` matches any run of characters (dots included), `?` matches one character.
pub(crate) fn glob_match(p: &[char], t: &[char]) -> bool {
    let (mut i, mut j) = (0usize, 0usize);
    let (mut star, mut mark) = (usize::MAX, 0usize);
    while j < t.len() {
        if i < p.len() && (p[i] == '?' || p[i] == t[j]) && p[i] != '*' { i += 1; j += 1; }
        else if i < p.len() && p[i] == '*' { star = i; mark = j; i += 1; }
        else if star != usize::MAX { i = star + 1; mark += 1; j = mark; }
        else { return false; }
    }
    while i < p.len() && p[i] == '*' { i += 1; }
    i == p.len()
}

/// Turns a user pattern into a list of plain globs. `/` paths (`model/layers/0..31/q_proj`)
/// are converted to dotted names; top-level `|` separates alternatives.
pub(crate) fn norm_patterns(pat: &str) -> Vec<Vec<char>> {
    let mut p = pat.trim().to_string();
    if p.contains('/') {
        let segs: Vec<String> = p.split('/').filter(|s| !s.is_empty()).map(|s| {
            let rangeish = s.contains("..") && s.chars().all(|c| c.is_ascii_digit() || c == '.' || c == ',' || c == '-');
            if rangeish { format!("({s})") } else { s.to_string() }
        }).collect();
        p = segs.join(".");
    }
    let mut out = vec![];
    for e in glob_expand(&p) {
        for alt in e.split('|') {
            let a = alt.trim();
            if !a.is_empty() { out.push(a.chars().collect::<Vec<char>>()); }
        }
    }
    out
}

/// A pattern selects a tensor if it matches the whole name or any dotted prefix of it,
/// so a module path such as `model.layers.3.self_attn.q_proj` takes its weight and bias.
pub(crate) fn name_matches(p: &[char], name: &str) -> bool {
    let t: Vec<char> = name.chars().collect();
    if glob_match(p, &t) { return true; }
    for (i, &c) in t.iter().enumerate() { if c == '.' && glob_match(p, &t[..i]) { return true; } }
    false
}

pub(crate) fn loc_of(layout: &[Span], x: usize) -> Option<(usize, usize, usize)> {
    let k = layout.partition_point(|s| s.start <= x).checked_sub(1)?;
    let s = &layout[k];
    if x >= s.start + s.count { return None; }
    let local = x - s.start;
    if s.shape.len() >= 2 && s.shape[0] > 0 {
        let cols = s.count / s.shape[0];
        Some((k, local / cols, local % cols))
    } else {
        Some((k, local, 0))
    }
}
