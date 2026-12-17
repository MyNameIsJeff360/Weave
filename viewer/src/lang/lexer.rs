//! Turns script text into tokens.

use crate::lang::value::fnum;

#[derive(Clone, PartialEq)]
pub(crate) enum TokenKind { Num(f64), Str(String), Word(String), Var(String), Path(String), Op(&'static str), Nl }

pub(crate) struct Token { pub(crate) tk: TokenKind, pub(crate) line: usize }

pub(crate) static OPS2: [&str; 7] = ["<-", "->", "==", "!=", "<=", ">=", ".."];

pub(crate) fn op1(c: char) -> Option<&'static str> {
    Some(match c {
        '+' => "+", '-' => "-", '*' => "*", '%' => "%", '^' => "^", '(' => "(", ')' => ")", '[' => "[", ']' => "]",
        '{' => "{", '}' => "}", ',' => ",", '<' => "<", '>' => ">", '=' => "=",
        _ => return None,
    })
}

pub(crate) fn tk_desc(t: &TokenKind) -> String {
    match t {
        TokenKind::Num(n) => fnum(*n),
        TokenKind::Str(s) => format!("\"{s}\""),
        TokenKind::Word(w) => format!("'{w}'"),
        TokenKind::Var(v) => format!("${v}"),
        TokenKind::Path(p) => p.clone(),
        TokenKind::Op(o) => format!("'{o}'"),
        TokenKind::Nl => "end of line".to_string(),
    }
}

pub(crate) fn is_kw(w: &str) -> bool {
    ["say", "each", "in", "when", "otherwise", "until", "to", "give", "stop", "skip", "expect", "use", "sync", "and", "or", "not", "snapshot", "restore", "import", "repeat", "while", "try", "rescue"].contains(&w)
}

pub(crate) fn value_end(out: &[Token]) -> bool {
    matches!(out.last().map(|t| &t.tk), Some(TokenKind::Num(_)) | Some(TokenKind::Str(_)) | Some(TokenKind::Var(_)) | Some(TokenKind::Path(_)) | Some(TokenKind::Op(")")) | Some(TokenKind::Op("]")))
}

pub(crate) fn lex(src: &str) -> Result<Vec<Token>, String> {
    let ch: Vec<char> = src.chars().collect();
    let (mut i, mut line) = (0usize, 1usize);
    let mut out: Vec<Token> = vec![];
    while i < ch.len() {
        let c = ch[i];
        if c == '\n' {
            if !matches!(out.last().map(|t| &t.tk), None | Some(TokenKind::Nl)) { out.push(Token { tk: TokenKind::Nl, line }); }
            line += 1;
            i += 1;
            continue;
        }
        if c == ' ' || c == '\t' || c == '\r' { i += 1; continue; }
        if c == '-' && i + 1 < ch.len() && ch[i + 1] == '-' {
            while i < ch.len() && ch[i] != '\n' { i += 1; }
            continue;
        }
        if c.is_ascii_digit() || (c == '.' && i + 1 < ch.len() && ch[i + 1].is_ascii_digit()) {
            let st = i;
            while i < ch.len() && ch[i].is_ascii_digit() { i += 1; }
            if i + 1 < ch.len() && ch[i] == '.' && ch[i + 1].is_ascii_digit() {
                i += 1;
                while i < ch.len() && ch[i].is_ascii_digit() { i += 1; }
            }
            if i < ch.len() && (ch[i] == 'e' || ch[i] == 'E') {
                let mut j = i + 1;
                if j < ch.len() && (ch[j] == '+' || ch[j] == '-') { j += 1; }
                if j < ch.len() && ch[j].is_ascii_digit() {
                    while j < ch.len() && ch[j].is_ascii_digit() { j += 1; }
                    i = j;
                }
            }
            let txt: String = ch[st..i].iter().collect();
            let n = txt.parse::<f64>().map_err(|_| format!("line {line}: bad number '{txt}'"))?;
            out.push(Token { tk: TokenKind::Num(n), line });
            continue;
        }
        if c == '"' {
            i += 1;
            let mut s = String::new();
            let mut closed = false;
            while i < ch.len() {
                let d = ch[i];
                if d == '\\' && i + 1 < ch.len() {
                    s.push(match ch[i + 1] { 'n' => '\n', 't' => '\t', o => o });
                    i += 2;
                    continue;
                }
                if d == '"' { closed = true; i += 1; break; }
                s.push(d);
                i += 1;
            }
            if !closed { return Err(format!("line {line}: unterminated string")); }
            out.push(Token { tk: TokenKind::Str(s), line });
            continue;
        }
        if c == '$' {
            i += 1;
            let st = i;
            while i < ch.len() && (ch[i].is_alphanumeric() || ch[i] == '_') { i += 1; }
            if st == i { return Err(format!("line {line}: '$' must be followed by a name")); }
            out.push(Token { tk: TokenKind::Var(ch[st..i].iter().collect()), line });
            continue;
        }
        if c.is_alphabetic() || c == '_' {
            let st = i;
            while i < ch.len() && (ch[i].is_alphanumeric() || ch[i] == '_') { i += 1; }
            out.push(Token { tk: TokenKind::Word(ch[st..i].iter().collect()), line });
            continue;
        }
        if c == '/' {
            if value_end(&out) {
                out.push(Token { tk: TokenKind::Op("/"), line });
                i += 1;
                continue;
            }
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
            out.push(Token { tk: TokenKind::Path(ch[st..i].iter().collect()), line });
            continue;
        }
        if i + 1 < ch.len() {
            let two: String = [ch[i], ch[i + 1]].iter().collect();
            if let Some(o) = OPS2.iter().find(|o| **o == two.as_str()) {
                out.push(Token { tk: TokenKind::Op(*o), line });
                i += 2;
                continue;
            }
        }
        if c == '[' && i > 0 && !ch[i - 1].is_whitespace() && value_end(&out) {
            out.push(Token { tk: TokenKind::Op("idx["), line });
            i += 1;
            continue;
        }
        if let Some(o) = op1(c) { out.push(Token { tk: TokenKind::Op(o), line }); i += 1; continue; }
        let hint = if c == '\\' || c == ':' {
            "  (a file path must be inside quotes, e.g.  import \"C:/models/x.safetensors\"  - forward slashes are easiest; backslashes must be doubled)"
        } else { "" };
        return Err(format!("line {line}: unexpected character '{c}'{hint}"));
    }
    Ok(out)
}
