//! The interpreter: state, limits and the entry points that run a script on a working copy of the weights.

pub(crate) mod actions;
pub(crate) mod address;
pub(crate) mod builtins;
pub(crate) mod exec;
pub(crate) mod expr;
pub(crate) mod pipeline;
pub(crate) mod reads;
pub(crate) mod selection;

use std::collections::HashMap;
use std::rc::Rc;
use crate::lang::ast::Stmt;
use crate::lang::parser::parse_program;
use crate::lang::value::Val;
use crate::model::{Model, Span};

pub(crate) const MAX_STEPS: u64 = 3_000_000;

pub(crate) struct Func { pub(crate) params: Vec<String>, pub(crate) body: Rc<Vec<Stmt>> }

pub(crate) enum Flow { Normal, Stop, Skip, Give(Val) }

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Kind { Nothing, Changed, Stat, Shown }

pub(crate) struct Interp {
    pub(crate) nl: usize,
    pub(crate) c: usize,
    pub(crate) sz: usize,
    pub(crate) nw: usize,
    pub(crate) base: usize,
    pub(crate) data: Vec<Vec<f32>>,
    pub(crate) target: u8,
    pub(crate) log: Vec<String>,
    pub(crate) src: Vec<String>,
    pub(crate) globals: HashMap<String, Val>,
    pub(crate) scopes: Vec<HashMap<String, Val>>,
    pub(crate) funcs: Vec<Func>,
    pub(crate) layout: Vec<Span>,
    pub(crate) inputs: Vec<(String, String)>, // (path, sha256) of every file loaded by `import`
    pub(crate) snaps: HashMap<String, Vec<Vec<f32>>>,
    pub(crate) rt: usize,
    pub(crate) steps: u64,
    pub(crate) line: usize,
    pub(crate) opn: u32,
    pub(crate) rng: u32,
    pub(crate) nest: usize,
    pub(crate) kind: Kind,
    /// Set by `import "path"` to the freshly loaded model; picked up by the caller
    /// once the script finishes so the viewer can adopt it.
    pub(crate) imported: Option<Model>,
}

impl Interp {
    /// `m` is `None` when the script is run with no model loaded yet — in that case
    /// every address is unavailable until an `import "path"` statement runs.
    pub(crate) fn new(m: Option<&Model>, src: &str) -> Interp {
        let nl: usize;
        let c: usize;
        let sz: usize;
        let nw: usize;
        let base: usize;
        let data: Vec<Vec<f32>>;
        let step: u32;
        match m {
            Some(m) => {
                nl = m.nl; c = m.c; sz = m.sz(); nw = m.nw(); base = m.base;
                data = m.tensors[..m.base].iter().map(|t| t.data.clone()).collect();
                step = m.step.unwrap_or(0);
            }
            None => { nl = 0; c = 0; sz = 0; nw = 0; base = 0; data = vec![]; step = 0; }
        }
        let layout: Vec<Span> = m.map(|m| m.layout()).unwrap_or_default();
        let mut g = HashMap::new();
        g.insert("depth".to_string(), Val::Num(nl as f64));
        g.insert("width".to_string(), Val::Num(c as f64));
        g.insert("params".to_string(), Val::Num((nl * sz) as f64));
        g.insert("pi".to_string(), Val::Num(std::f64::consts::PI));
        g.insert("e".to_string(), Val::Num(std::f64::consts::E));
        g.insert("step".to_string(), Val::Num(step as f64));
        Interp {
            nl, c, sz, nw, base, data,
            target: 2, log: vec![], src: src.lines().map(|s| s.to_string()).collect(),
            globals: g, scopes: vec![], funcs: vec![], layout, inputs: vec![], snaps: HashMap::new(), rt: 0,
            steps: 0, line: 0, opn: 0, rng: 0x1234567, nest: 0, kind: Kind::Nothing,
            imported: None,
        }
    }

    pub(crate) fn say(&mut self, s: String) {
        if self.log.len() < 400 { self.log.push(s); } else if self.log.len() == 400 { self.log.push("… (output truncated)".into()); }
    }

    pub(crate) fn lookup(&self, n: &str) -> Result<Val, String> {
        if let Some(sc) = self.scopes.last() { if let Some(v) = sc.get(n) { return Ok(v.clone()); } }
        if let Some(v) = self.globals.get(n) { return Ok(v.clone()); }
        Err(format!("${n} has no value yet (set it with  {n} <- ...)"))
    }

    pub(crate) fn set_var(&mut self, n: &str, v: Val) {
        if let Some(sc) = self.scopes.last_mut() { sc.insert(n.to_string(), v); } else { self.globals.insert(n.to_string(), v); }
    }
}

/// Parses and runs a script on a copy of the model tensors. Nothing is applied here:
/// the caller decides (dry run vs apply). Any error aborts the whole script.
pub(crate) fn run_script(m: Option<&Model>, src: &str) -> Result<(Vec<Vec<f32>>, Vec<String>, Option<Model>), String> {
    let (d, l, i, _) = run_script_ex(m, src)?;
    Ok((d, l, i))
}

/// Like `run_script`, but also returns (path, sha256) for every file the script imported.
pub(crate) fn run_script_ex(m: Option<&Model>, src: &str) -> Result<(Vec<Vec<f32>>, Vec<String>, Option<Model>, Vec<(String, String)>), String> {
    let prog = parse_program(src)?;
    let mut it = Interp::new(m, src);
    it.exec_block(&prog)?;
    Ok((it.data, it.log, it.imported, it.inputs))
}
