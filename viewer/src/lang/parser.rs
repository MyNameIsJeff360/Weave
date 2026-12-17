//! Turns tokens into statements and expressions, including pipes and the word/path address forms.

use std::rc::Rc;
use crate::lang::ast::{Expr, FmtPart, Stage, Stmt, StmtKind, is_tensor_call};
use crate::lang::lexer::{Token, TokenKind, is_kw, lex, tk_desc};

pub(crate) struct Parser { pub(crate) t: Vec<Token>, pub(crate) p: usize, pub(crate) nopipe: bool }

impl Parser {
    pub(crate) fn peek(&self) -> Option<&TokenKind> { self.t.get(self.p).map(|x| &x.tk) }
    pub(crate) fn peek_at(&self, k: usize) -> Option<&TokenKind> { self.t.get(self.p + k).map(|x| &x.tk) }
    pub(crate) fn line(&self) -> usize { self.t.get(self.p).or(self.t.last()).map(|x| x.line).unwrap_or(1) }
    pub(crate) fn bump(&mut self) -> Option<TokenKind> {
        let t = self.t.get(self.p).map(|x| x.tk.clone());
        if t.is_some() { self.p += 1; }
        t
    }
    pub(crate) fn is_op(&self, o: &str) -> bool { matches!(self.peek(), Some(TokenKind::Op(x)) if *x == o) }
    pub(crate) fn eat_op(&mut self, o: &str) -> bool { if self.is_op(o) { self.p += 1; true } else { false } }
    pub(crate) fn eat_word(&mut self, w: &str) -> bool {
        if matches!(self.peek(), Some(TokenKind::Word(x)) if x == w) { self.p += 1; true } else { false }
    }
    pub(crate) fn skip_nl(&mut self) { while matches!(self.peek(), Some(TokenKind::Nl)) { self.p += 1; } }
    pub(crate) fn here(&self) -> String { self.peek().map(tk_desc).unwrap_or_else(|| "the end of the script".to_string()) }
    pub(crate) fn err(&self, m: String) -> String { format!("line {}: {}", self.line(), m) }
    pub(crate) fn expect_op(&mut self, o: &str) -> Result<(), String> {
        if self.eat_op(o) { Ok(()) } else { Err(self.err(format!("expected '{o}' but found {}", self.here()))) }
    }
    pub(crate) fn end_stmt(&mut self) -> Result<(), String> {
        match self.peek() {
            None | Some(TokenKind::Nl) | Some(TokenKind::Op("}")) => Ok(()),
            Some(t) => Err(self.err(format!("unexpected {} (one statement per line)", tk_desc(t)))),
        }
    }
    pub(crate) fn word_after_nl(&self, w: &str) -> bool {
        let mut k = self.p;
        while matches!(self.t.get(k).map(|x| &x.tk), Some(TokenKind::Nl)) { k += 1; }
        matches!(self.t.get(k).map(|x| &x.tk), Some(TokenKind::Word(x)) if x == w)
    }
    pub(crate) fn block(&mut self) -> Result<Vec<Stmt>, String> {
        self.skip_nl();
        self.expect_op("{")?;
        let mut v = vec![];
        loop {
            self.skip_nl();
            if self.eat_op("}") { break; }
            if self.peek().is_none() { return Err(self.err("missing '}' at the end of a block".into())); }
            v.push(self.stmt()?);
        }
        Ok(v)
    }

    pub(crate) fn stmt(&mut self) -> Result<Stmt, String> {
        let line = self.line();
        let mut compound = false;
        let k = match self.peek().cloned() {
            Some(TokenKind::Word(w)) if is_kw(&w) => match w.as_str() {
                "say" => {
                    self.p += 1;
                    let mut a = vec![];
                    while self.starts_primary() {
                        let x = self.atom_arg()?;
                        a.push(if matches!(x, Expr::Path(_) | Expr::Var(_)) || is_tensor_call(&x) { self.pipeline_from(x)? } else { x });
                    }
                    StmtKind::Say(a)
                }
                "each" => {
                    compound = true;
                    self.p += 1;
                    let var = match self.bump() { Some(TokenKind::Word(n)) if !is_kw(&n) => n, _ => return Err(self.err("each needs a name:  each i in 0..9 { ... }".into())) };
                    let mut var2 = None;
                    if self.eat_op(",") {
                        var2 = match self.bump() { Some(TokenKind::Word(n)) if !is_kw(&n) => Some(n), _ => return Err(self.err("each i, x in list { ... }".into())) };
                    }
                    if !self.eat_word("in") { return Err(self.err("expected 'in' after the loop name".into())); }
                    let it = self.expr()?;
                    let body = self.block()?;
                    StmtKind::Each(var, var2, it, body)
                }
                "while" => {
                    compound = true;
                    self.p += 1;
                    let c = self.expr()?;
                    let b = self.block()?;
                    StmtKind::Until(Expr::Not(Box::new(c)), b)
                }
                "try" => {
                    compound = true;
                    self.p += 1;
                    let b = self.block()?;
                    let mut r = vec![];
                    if self.word_after_nl("rescue") { self.skip_nl(); self.p += 1; r = self.block()?; }
                    StmtKind::Try(b, r)
                }
                "when" => {
                    compound = true;
                    self.p += 1;
                    let c = self.expr()?;
                    let b = self.block()?;
                    let mut arms = vec![(c, b)];
                    let mut els = vec![];
                    while self.word_after_nl("otherwise") {
                        self.skip_nl();
                        self.p += 1;
                        if self.eat_word("when") {
                            let c = self.expr()?;
                            let b = self.block()?;
                            arms.push((c, b));
                        } else {
                            els = self.block()?;
                            break;
                        }
                    }
                    StmtKind::When(arms, els)
                }
                "until" => {
                    compound = true;
                    self.p += 1;
                    let c = self.expr()?;
                    let b = self.block()?;
                    StmtKind::Until(c, b)
                }
                "to" => {
                    compound = true;
                    self.p += 1;
                    let name = match self.bump() { Some(TokenKind::Word(n)) if !is_kw(&n) => n, _ => return Err(self.err("'to' needs a function name:  to name a b { ... }".into())) };
                    let mut ps = vec![];
                    while let Some(TokenKind::Word(q)) = self.peek().cloned() {
                        if is_kw(&q) { break; }
                        ps.push(q);
                        self.p += 1;
                    }
                    let body = self.block()?;
                    StmtKind::To(name, ps, Rc::new(body))
                }
                "give" => {
                    self.p += 1;
                    if matches!(self.peek(), None | Some(TokenKind::Nl) | Some(TokenKind::Op("}"))) { StmtKind::Give(None) } else { StmtKind::Give(Some(self.expr()?)) }
                }
                "snapshot" | "restore" | "import" => {
                    self.p += 1;
                    if !self.starts_primary() {
                        let hint = if w == "import" { "a file path:  import \"model.bin\"".to_string() } else { format!("a name:  {w} \"before\"") };
                        return Err(self.err(format!("{w} needs {hint}")));
                    }
                    let a = self.atom_arg()?;
                    match w.as_str() {
                        "snapshot" => StmtKind::Snapshot(a),
                        "restore" => StmtKind::Restore(a),
                        _ => StmtKind::Import(a),
                    }
                }
                "repeat" => {
                    compound = true;
                    self.p += 1;
                    let n = self.expr()?;
                    let b = self.block()?;
                    StmtKind::Repeat(n, b)
                }
                "stop" => { self.p += 1; StmtKind::Stop }
                "skip" => { self.p += 1; StmtKind::Skip }
                "expect" => {
                    self.p += 1;
                    let c = self.expr()?;
                    let m = if self.starts_primary() { Some(self.atom_arg()?) } else { None };
                    StmtKind::Expect(c, m)
                }
                "use" => {
                    self.p += 1;
                    match self.bump() { Some(TokenKind::Word(m)) => StmtKind::Use(m), _ => return Err(self.err("use raw | ema | both".into())) }
                }
                "sync" => {
                    self.p += 1;
                    match self.bump() { Some(TokenKind::Word(m)) => StmtKind::Sync(m), _ => return Err(self.err("sync ema | sync raw".into())) }
                }
                _ => return Err(self.err(format!("'{w}' can't start a statement"))),
            },
            Some(TokenKind::Word(w)) if matches!(self.peek_at(1), Some(TokenKind::Op("<-"))) => {
                self.p += 2;
                let e = self.expr()?;
                StmtKind::Let(w, e)
            }
            Some(TokenKind::Word(w)) if !matches!(w.as_str(), "layer" | "out" | "tap" | "tensor") && !matches!(self.peek_at(1), None | Some(TokenKind::Nl) | Some(TokenKind::Op("(")) | Some(TokenKind::Op("}")) | Some(TokenKind::Op("->"))) => {
                return Err(self.err(format!("unknown command '{w}'  (commands: say each repeat while when until try to give stop skip expect use sync snapshot restore; store values with  name <- value; weight paths start with /)")));
            }
            _ => StmtKind::Do(self.expr()?),
        };
        if !compound { self.end_stmt()?; }
        Ok(Stmt { line, k })
    }

    pub(crate) fn starts_primary(&self) -> bool {
        match self.peek() {
            Some(TokenKind::Num(_)) | Some(TokenKind::Str(_)) | Some(TokenKind::Var(_)) | Some(TokenKind::Path(_)) => true,
            Some(TokenKind::Op("(")) | Some(TokenKind::Op("[")) => true,
            Some(TokenKind::Op("-")) => matches!(self.peek_at(1), Some(TokenKind::Num(_))),
            Some(TokenKind::Word(w)) => !is_kw(w),
            _ => false,
        }
    }

    pub(crate) fn call_args(&mut self, name: String) -> Result<Expr, String> {
        self.expect_op("(")?;
        let mut a = vec![];
        if !self.is_op(")") {
            loop {
                a.push(self.expr()?);
                if !self.eat_op(",") { break; }
            }
        }
        self.expect_op(")")?;
        Ok(Expr::Call(name, a))
    }

    /// A single value with no infix operators: used for action arguments, `say` items and list items.
    pub(crate) fn atom_arg(&mut self) -> Result<Expr, String> {
        match self.bump() {
            Some(TokenKind::Num(n)) => Ok(Expr::Num(n)),
            Some(TokenKind::Op("-")) => match self.bump() {
                Some(TokenKind::Num(n)) => Ok(Expr::Num(-n)),
                _ => Err(self.err("'-' must be followed by a number here (use parentheses for arithmetic)".into())),
            },
            Some(TokenKind::Str(s)) => if s.contains('{') || s.contains('}') { self.interp(&s) } else { Ok(Expr::Str(s)) },
            Some(TokenKind::Var(v)) => {
                let mut e = Expr::Var(v);
                while self.is_op("idx[") {
                    self.p += 1;
                    let ix = self.expr()?;
                    self.expect_op("]")?;
                    e = Expr::Index(Box::new(e), Box::new(ix));
                }
                Ok(e)
            }
            Some(TokenKind::Path(p)) => Ok(Expr::Path(p)),
            Some(TokenKind::Op("(")) => {
                let saved = self.nopipe;
                self.nopipe = false;
                let e = self.expr();
                self.nopipe = saved;
                let e = e?;
                self.expect_op(")")?;
                Ok(e)
            }
            Some(TokenKind::Op("[")) => {
                let mut v = vec![];
                loop {
                    self.skip_nl();
                    if self.eat_op("]") { break; }
                    if self.eat_op(",") { continue; }
                    if !self.starts_primary() { return Err(self.err(format!("unexpected {} in a list", self.here()))); }
                    v.push(self.atom_arg()?);
                }
                Ok(Expr::List(v))
            }
            Some(TokenKind::Word(w)) => {
                if matches!(w.as_str(), "layer" | "out" | "tap") && self.starts_selector(&w) { return self.named_path(w); }
                if w == "tensor" && matches!(self.peek(), Some(TokenKind::Str(_)) | Some(TokenKind::Op("["))) {
                    let a = self.atom_arg()?;
                    return Ok(Expr::Call("tensor".to_string(), vec![a]));
                }
                if self.is_op("(") && !is_kw(&w) { self.call_args(w) } else {
                    Ok(match w.as_str() { "true" => Expr::Bool(true), "false" => Expr::Bool(false), _ => Expr::Str(w) })
                }
            }
            Some(t) => Err(self.err(format!("unexpected {}", tk_desc(&t)))),
            None => Err(self.err("unexpected end of the script".into())),
        }
    }

    /// Text with {expr} / {expr:.N} holes.
    pub(crate) fn interp(&self, s: &str) -> Result<Expr, String> {
        let ch: Vec<char> = s.chars().collect();
        let mut parts: Vec<FmtPart> = vec![];
        let mut lit = String::new();
        let mut i = 0;
        while i < ch.len() {
            let c = ch[i];
            if c == '{' && i + 1 < ch.len() && ch[i + 1] == '{' { lit.push('{'); i += 2; continue; }
            if c == '}' && i + 1 < ch.len() && ch[i + 1] == '}' { lit.push('}'); i += 2; continue; }
            if c == '{' {
                let mut j = i + 1;
                while j < ch.len() && ch[j] != '}' { j += 1; }
                if j >= ch.len() { return Err(self.err("unclosed '{' in text (write {{ for a literal brace)".into())); }
                let inner: String = ch[i + 1..j].iter().collect();
                let (code, prec) = match inner.rfind(":.") {
                    Some(k) if k + 2 < inner.len() && inner[k + 2..].chars().all(|d| d.is_ascii_digit()) => (inner[..k].to_string(), inner[k + 2..].parse::<usize>().ok()),
                    _ => (inner.clone(), None),
                };
                let toks = lex(&code).map_err(|e| self.err(e))?;
                let mut sub = Parser { t: toks, p: 0, nopipe: false };
                let e = sub.expr().map_err(|e| self.err(format!("in {{{}}}: {}", code, e)))?;
                if sub.p < sub.t.len() { return Err(self.err(format!("unexpected {} inside {{{}}} (variables are written {{$name}})", tk_desc(&sub.t[sub.p].tk), code))); }
                if !lit.is_empty() { parts.push(FmtPart::Lit(std::mem::take(&mut lit))); }
                parts.push(FmtPart::Ex(e, prec));
                i = j + 1;
                continue;
            }
            lit.push(c);
            i += 1;
        }
        if !lit.is_empty() { parts.push(FmtPart::Lit(lit)); }
        Ok(Expr::Fmt(parts))
    }

    pub(crate) fn starts_selector(&self, part: &str) -> bool {
        match self.peek() {
            Some(TokenKind::Num(_)) | Some(TokenKind::Var(_)) | Some(TokenKind::Op("*")) | Some(TokenKind::Op("[")) => true,
            Some(TokenKind::Op("-")) => matches!(self.peek_at(1), Some(TokenKind::Num(_))),
            Some(TokenKind::Word(_)) => part == "tap",
            _ => false,
        }
    }

    pub(crate) fn sel_atom(&mut self, part: &str) -> Result<String, String> {
        match self.bump() {
            Some(TokenKind::Num(n)) => { if n.fract() != 0.0 { return Err(self.err(format!("{part} needs a whole number"))); } Ok(format!("{}", n as i64)) }
            Some(TokenKind::Var(v)) => Ok(format!("${v}")),
            Some(TokenKind::Op("*")) => Ok("*".to_string()),
            Some(TokenKind::Op("-")) => match self.bump() {
                Some(TokenKind::Num(n)) => Ok(format!("-{}", n as i64)),
                _ => Err(self.err(format!("expected a number after '-' in the {part} selector"))),
            },
            Some(TokenKind::Word(w)) if part == "tap" => Ok(w),
            _ => Err(self.err(format!("expected a {part} selector (number, a..b range, [list], * or $var)"))),
        }
    }

    pub(crate) fn range_atom(&mut self, part: &str) -> Result<String, String> {
        let a = self.sel_atom(part)?;
        if self.eat_op("..") { let b = self.sel_atom(part)?; Ok(format!("{a}..{b}")) } else { Ok(a) }
    }

    pub(crate) fn selector(&mut self, part: &str) -> Result<String, String> {
        if self.eat_op("[") {
            let mut v = vec![];
            loop {
                if self.eat_op("]") { break; }
                if self.eat_op(",") { continue; }
                v.push(self.range_atom(part)?);
            }
            if v.is_empty() { return Err(self.err(format!("empty list in the {part} selector"))); }
            return Ok(v.join(","));
        }
        self.range_atom(part)
    }

    /// `layer 3 out 5 in 2 tap center` -> the path /3/5/2/center
    pub(crate) fn named_path(&mut self, first: String) -> Result<Expr, String> {
        let (mut layer, mut out, mut inn, mut tap) = (None::<String>, None::<String>, None::<String>, None::<String>);
        let mut bias = false;
        let mut part = first;
        loop {
            if part == "bias" { bias = true; } else {
                let sel = self.selector(&part)?;
                match part.as_str() { "layer" => layer = Some(sel), "out" => out = Some(sel), "in" => inn = Some(sel), _ => tap = Some(sel) }
            }
            match self.peek() {
                Some(TokenKind::Word(n)) if ["layer", "out", "in", "tap", "bias"].contains(&n.as_str()) => { part = n.clone(); self.p += 1; }
                _ => break,
            }
        }
        let mut segs = vec![layer.unwrap_or_else(|| "*".to_string()), out.unwrap_or_else(|| "*".to_string())];
        if bias {
            if inn.is_some() || tap.is_some() { return Err(self.err("a bias has no 'in' or 'tap'".into())); }
            segs.push("bias".to_string());
        } else if inn.is_some() || tap.is_some() {
            segs.push(inn.unwrap_or_else(|| "*".to_string()));
            if let Some(t) = tap { segs.push(t); }
        }
        Ok(Expr::Path(format!("/{}", segs.join("/"))))
    }

    pub(crate) fn more_stages(&mut self) -> bool {
        let save = self.p;
        self.skip_nl();
        if self.eat_op("->") { true } else { self.p = save; false }
    }

    pub(crate) fn stage(&mut self) -> Result<Stage, String> {
        match self.bump() {
            Some(TokenKind::Op(o)) if ["+", "-", "*", "/", "=", "%"].contains(&o) => {
                let a = self.atom_arg()?;
                Ok(Stage { verb: o.to_string(), args: vec![a] })
            }
            Some(TokenKind::Word(w)) => {
                if w == "per" {
                    return match self.bump() {
                        Some(TokenKind::Word(g)) => Ok(Stage { verb: w, args: vec![Expr::Str(g)] }),
                        _ => Err(self.err("per layer | per out | per in | per kernel | per tensor | per row | per col".into())),
                    };
                }
                if w == "map" || w == "keep" {
                    let saved = self.nopipe;
                    self.nopipe = true;
                    let e = self.expr();
                    self.nopipe = saved;
                    return Ok(Stage { verb: w, args: vec![e?] });
                }
                if w == "where" {
                    let kind = match self.bump() {
                        Some(TokenKind::Word(k)) if k == "abs" || k == "w" || k == "norm" => k,
                        _ => return Err(self.err("where abs|w|norm < value".into())),
                    };
                    let op = match self.bump() {
                        Some(TokenKind::Op(o)) if ["<", ">", "<=", ">="].contains(&o) => o,
                        _ => return Err(self.err("where needs '<' or '>'".into())),
                    };
                    let v = self.atom_arg()?;
                    return Ok(Stage { verb: w, args: vec![Expr::Str(kind), Expr::Str(op.to_string()), v] });
                }
                let mut args = vec![];
                while self.starts_primary() { args.push(self.atom_arg()?); }
                Ok(Stage { verb: w, args })
            }
            _ => Err(self.err("expected an action or filter after '->' (zero, set, scale, small, rms ...)".into())),
        }
    }

    pub(crate) fn pipeline_from(&mut self, src: Expr) -> Result<Expr, String> {
        let mut stages = vec![];
        while self.more_stages() { stages.push(self.stage()?); }
        if stages.is_empty() { Ok(src) } else { Ok(Expr::Pipe(Box::new(src), stages)) }
    }

    pub(crate) fn expr(&mut self) -> Result<Expr, String> { self.or() }
    pub(crate) fn or(&mut self) -> Result<Expr, String> {
        let mut l = self.and()?;
        while self.eat_word("or") { let r = self.and()?; l = Expr::Bin("or", Box::new(l), Box::new(r)); }
        Ok(l)
    }
    pub(crate) fn and(&mut self) -> Result<Expr, String> {
        let mut l = self.not()?;
        while self.eat_word("and") { let r = self.not()?; l = Expr::Bin("and", Box::new(l), Box::new(r)); }
        Ok(l)
    }
    pub(crate) fn not(&mut self) -> Result<Expr, String> {
        if self.eat_word("not") { let x = self.not()?; return Ok(Expr::Not(Box::new(x))); }
        self.cmp()
    }
    pub(crate) fn cmp(&mut self) -> Result<Expr, String> {
        let l = self.range()?;
        let op: &'static str = match self.peek() {
            Some(TokenKind::Op(o)) if ["==", "!=", "<", ">", "<=", ">="].contains(o) => *o,
            _ => return Ok(l),
        };
        self.p += 1;
        let r = self.range()?;
        Ok(Expr::Bin(op, Box::new(l), Box::new(r)))
    }
    pub(crate) fn range(&mut self) -> Result<Expr, String> {
        let a = self.add()?;
        if self.eat_op("..") { let b = self.add()?; return Ok(Expr::Range(Box::new(a), Box::new(b))); }
        Ok(a)
    }
    pub(crate) fn add(&mut self) -> Result<Expr, String> {
        let mut l = self.mul()?;
        loop {
            let op: &'static str = if self.is_op("+") { "+" } else if self.is_op("-") { "-" } else { break };
            self.p += 1;
            let r = self.mul()?;
            l = Expr::Bin(op, Box::new(l), Box::new(r));
        }
        Ok(l)
    }
    pub(crate) fn mul(&mut self) -> Result<Expr, String> {
        let mut l = self.pow()?;
        loop {
            let op: &'static str = if self.is_op("*") { "*" } else if self.is_op("/") { "/" } else if self.is_op("%") { "%" } else { break };
            self.p += 1;
            let r = self.pow()?;
            l = Expr::Bin(op, Box::new(l), Box::new(r));
        }
        Ok(l)
    }
    pub(crate) fn pow(&mut self) -> Result<Expr, String> {
        let b = self.unary()?;
        if self.eat_op("^") { let e = self.pow()?; return Ok(Expr::Bin("^", Box::new(b), Box::new(e))); }
        Ok(b)
    }
    pub(crate) fn unary(&mut self) -> Result<Expr, String> {
        if self.eat_op("-") { let x = self.unary()?; return Ok(Expr::Neg(Box::new(x))); }
        self.primary()
    }
    pub(crate) fn primary(&mut self) -> Result<Expr, String> {
        let a = self.atom_arg()?;
        if !self.nopipe && (matches!(a, Expr::Path(_) | Expr::Var(_)) || is_tensor_call(&a)) { return self.pipeline_from(a); }
        Ok(a)
    }
}

pub(crate) fn parse_program(src: &str) -> Result<Vec<Stmt>, String> {
    let toks = lex(src)?;
    let mut p = Parser { t: toks, p: 0, nopipe: false };
    let mut v = vec![];
    loop {
        p.skip_nl();
        if p.peek().is_none() { break; }
        v.push(p.stmt()?);
    }
    Ok(v)
}
