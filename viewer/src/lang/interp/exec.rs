//! Running statements: assignments, loops, `try`, snapshots and `import`.

use std::path::Path;
use crate::receipt;
use crate::lang::ast::{Stmt, StmtKind};
use crate::lang::interp::{Flow, Func, Interp, Kind, MAX_STEPS};
use crate::lang::value::{Val, fnum, show, tname, to_int, truthy};
use crate::model::parse_model;

impl Interp {
    pub(crate) fn exec_block(&mut self, body: &[Stmt]) -> Result<Flow, String> {
        for st in body {
            self.steps += 1;
            if self.steps > MAX_STEPS { return Err(format!("line {}: script ran too long (endless loop?)", st.line)); }
            self.line = st.line;
            let fl = self.exec_stmt(st).map_err(|e| if e.starts_with("line ") { e } else { format!("line {}: {}", st.line, e) })?;
            if !matches!(fl, Flow::Normal) { return Ok(fl); }
        }
        Ok(Flow::Normal)
    }

    pub(crate) fn exec_stmt(&mut self, st: &Stmt) -> Result<Flow, String> {
        match &st.k {
            StmtKind::Say(args) => {
                let mut parts = vec![];
                for a in args { parts.push(show(&self.ev(a)?)); }
                self.say(parts.join(" "));
            }
            StmtKind::Let(n, e) => { let v = self.ev(e)?; self.set_var(n, v); }
            StmtKind::Do(e) => {
                self.kind = Kind::Nothing;
                let v = self.ev(e)?;
                let kd = self.kind;
                if self.nest == 0 {
                    let src = self.src.get(st.line - 1).map(|s| s.trim().to_string()).unwrap_or_default();
                    match (kd, &v) {
                        (Kind::Changed, Val::Num(n)) => self.say(format!("{:>3}  {}   → {} values changed", st.line, src, fnum(*n))),
                        (Kind::Stat, _) => self.say(format!("{:>3}  {}   = {}", st.line, src, show(&v))),
                        (Kind::Shown, _) => {}
                        (_, Val::None) | (_, Val::View(_)) => {}
                        _ => self.say(format!("{:>3}  {}   = {}", st.line, src, show(&v))),
                    }
                }
            }
            StmtKind::Each(var, var2, it, body) => {
                let items = match self.ev(it)? {
                    Val::List(l) => l,
                    o => return Err(format!("'each' needs a list or a range like 0..9, not a {}", tname(&o))),
                };
                self.nest += 1;
                for (idx, x) in items.into_iter().enumerate() {
                    match var2 {
                        Some(v2) => { self.set_var(var, Val::Num(idx as f64)); self.set_var(v2, x); }
                        None => self.set_var(var, x),
                    }
                    match self.exec_block(body)? {
                        Flow::Stop => break,
                        Flow::Give(v) => { self.nest -= 1; return Ok(Flow::Give(v)); }
                        _ => {}
                    }
                }
                self.nest -= 1;
            }
            StmtKind::When(arms, els) => {
                for (c, b) in arms {
                    if truthy(&self.ev(c)?) { return self.exec_block(b); }
                }
                return self.exec_block(els);
            }
            StmtKind::Until(c, body) => {
                self.nest += 1;
                loop {
                    self.steps += 1;
                    if self.steps > MAX_STEPS { return Err("script ran too long (endless loop?)".into()); }
                    if truthy(&self.ev(c)?) { break; }
                    match self.exec_block(body)? {
                        Flow::Stop => break,
                        Flow::Give(v) => { self.nest -= 1; return Ok(Flow::Give(v)); }
                        _ => {}
                    }
                }
                self.nest -= 1;
            }
            StmtKind::To(n, ps, body) => {
                let id = self.funcs.len();
                self.funcs.push(Func { params: ps.clone(), body: body.clone() });
                self.set_var(n, Val::Func(id));
            }
            StmtKind::Give(e) => {
                let v = match e { Some(e) => self.ev(e)?, None => Val::None };
                return Ok(Flow::Give(v));
            }
            StmtKind::Try(body, resc) => {
                let saved = self.data.clone();
                let (nest, depth) = (self.nest, self.scopes.len());
                self.nest += 1; // statements inside try/rescue are nested: no per-statement echo of the source line
                let res = self.exec_block(body);
                self.nest = nest;
                match res {
                    Ok(fl) => { if !matches!(fl, Flow::Normal) { return Ok(fl); } }
                    Err(e) => {
                        self.data = saved;
                        self.scopes.truncate(depth);
                        let msg = match e.strip_prefix("line ") { Some(r) => r.split_once(": ").map(|x| x.1).unwrap_or(r).to_string(), None => e.clone() };
                        self.set_var("error", Val::Str(msg));
                        self.nest += 1;
                        let r = self.exec_block(resc);
                        self.nest = nest;
                        return r;
                    }
                }
            }
            StmtKind::Snapshot(e) => {
                let n = show(&self.ev(e)?);
                let d = self.data.clone();
                self.snaps.insert(n.clone(), d);
                self.say(format!("      snapshot '{n}' saved"));
            }
            StmtKind::Restore(e) => {
                let n = show(&self.ev(e)?);
                match self.snaps.get(&n) {
                    Some(d) => { self.data = d.clone(); }
                    None => return Err(format!("no snapshot called '{n}' (make one with  snapshot \"{n}\")")),
                }
                self.say(format!("      restored snapshot '{n}'"));
            }
            StmtKind::Import(e) => {
                let path = show(&self.ev(e)?);
                let bytes = std::fs::read(&path).map_err(|err| format!("couldn't read \"{path}\": {err}"))?;
                let name = Path::new(&path).file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| path.clone());
                self.inputs.push((path.clone(), receipt::sha256_hex(&bytes)));
                let new_m = parse_model(name, &bytes)?;
                self.nl = new_m.nl;
                self.c = new_m.c;
                self.sz = new_m.sz();
                self.nw = new_m.nw();
                self.base = new_m.base;
                self.layout = new_m.layout();
                self.data = new_m.tensors[..new_m.base].iter().map(|t| t.data.clone()).collect();
                self.globals.insert("depth".to_string(), Val::Num(new_m.nl as f64));
                self.globals.insert("width".to_string(), Val::Num(new_m.c as f64));
                self.globals.insert("params".to_string(), Val::Num((new_m.nl * new_m.sz()) as f64));
                self.globals.insert("step".to_string(), Val::Num(new_m.step.unwrap_or(0) as f64));
                self.say(format!(
                    "      imported '{}' — {} layers × {} channels ({} values){}",
                    new_m.name, new_m.nl, new_m.c, new_m.n,
                    new_m.step.map(|s| format!(", step {s}")).unwrap_or_default()
                ));
                if new_m.pad > 0 {
                    self.say(format!("      note: not a stack of 3x3 conv layers - viewed as a flat {}x{} grid padded with {} zeros (dropped on save)", new_m.nl, new_m.c, new_m.pad));
                }
                self.imported = Some(new_m);
            }
            StmtKind::Repeat(n, body) => {
                let k = to_int(&self.ev(n)?)?;
                if k < 0 || k > 1_000_000 { return Err("repeat needs a count between 0 and 1000000".into()); }
                self.nest += 1;
                for _ in 0..k {
                    match self.exec_block(body)? {
                        Flow::Stop => break,
                        Flow::Give(v) => { self.nest -= 1; return Ok(Flow::Give(v)); }
                        _ => {}
                    }
                }
                self.nest -= 1;
            }
            StmtKind::Stop => return Ok(Flow::Stop),
            StmtKind::Skip => return Ok(Flow::Skip),
            StmtKind::Expect(c, m) => {
                if !truthy(&self.ev(c)?) {
                    let msg = match m { Some(m) => show(&self.ev(m)?), None => "expectation failed".to_string() };
                    return Err(msg);
                }
            }
            StmtKind::Use(w) => {
                let t = match w.as_str() { "raw" => 0u8, "ema" => 1, "both" => 2, _ => return Err("use raw | ema | both".into()) };
                if self.base == 1 && t != 0 { return Err("this file has no EMA weights; only 'use raw' works".into()); }
                self.target = t;
            }
            StmtKind::Sync(w) => {
                if self.base != 4 { return Err("sync needs a checkpoint with EMA weights".into()); }
                match w.as_str() {
                    "ema" => { let x = self.data[0].clone(); self.data[3] = x; }
                    "raw" => { let x = self.data[3].clone(); self.data[0] = x; }
                    _ => return Err("sync ema (ema := raw)  or  sync raw (raw := ema)".into()),
                }
            }
        }
        Ok(Flow::Normal)
    }
}
