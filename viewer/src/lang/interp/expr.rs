//! Evaluating expressions and calling user-defined functions.

use std::collections::HashMap;
use crate::lang::ast::{Expr, FmtPart};
use crate::lang::interp::{Flow, Interp};
use crate::lang::value::{Val, arith, idx_of, show, tname, to_int, truthy};

impl Interp {
    pub(crate) fn ev(&mut self, e: &Expr) -> Result<Val, String> {
        Ok(match e {
            Expr::Num(n) => Val::Num(*n),
            Expr::Str(s) => Val::Str(s.clone()),
            Expr::Bool(b) => Val::Bool(*b),
            Expr::Var(n) => self.lookup(n)?,
            Expr::Path(p) => Val::View(self.path_view(p)?),
            Expr::List(v) => {
                let mut o = vec![];
                for x in v { o.push(self.ev(x)?); }
                Val::List(o)
            }
            Expr::Neg(x) => match self.ev(x)? {
                Val::Num(n) => Val::Num(-n),
                Val::Kernel(k) => Val::Kernel(k.map(|a| -a)),
                o => return Err(format!("can't negate a {}", tname(&o))),
            },
            Expr::Not(x) => Val::Bool(!truthy(&self.ev(x)?)),
            Expr::Bin(op, a, b) => match *op {
                "and" => { let l = self.ev(a)?; if !truthy(&l) { l } else { self.ev(b)? } }
                "or" => { let l = self.ev(a)?; if truthy(&l) { l } else { self.ev(b)? } }
                _ => { let l = self.ev(a)?; let r = self.ev(b)?; arith(op, &l, &r)? }
            },
            Expr::Range(a, b) => {
                let lo = to_int(&self.ev(a)?)?;
                let hi = to_int(&self.ev(b)?)?;
                if hi - lo > 1_000_000 { return Err("range too large".into()); }
                Val::List((lo..=hi).map(|x| Val::Num(x as f64)).collect())
            }
            Expr::Call(n, args) => {
                let mut av = vec![];
                for a in args { av.push(self.ev(a)?); }
                if let Ok(Val::Func(id)) = self.lookup(n) { return self.call_user(id, av); }
                self.builtin(n, av)?
            }
            Expr::Index(b, i) => {
                let bv = self.ev(b)?;
                let iv = self.ev(i)?;
                match (&bv, &iv) {
                    (Val::List(l), Val::Num(_)) => { let k = idx_of(&iv, l.len(), "list index")?; l[k].clone() }
                    (Val::List(l), Val::List(ix)) => {
                        let mut o = vec![];
                        for x in ix { let k = idx_of(x, l.len(), "list index")?; o.push(l[k].clone()); }
                        Val::List(o)
                    }
                    (Val::Str(t), Val::Num(_)) => {
                        let chs: Vec<char> = t.chars().collect();
                        let k = idx_of(&iv, chs.len(), "text index")?;
                        Val::Str(chs[k].to_string())
                    }
                    _ => return Err(format!("can't index a {} with a {}", tname(&bv), tname(&iv))),
                }
            }
            Expr::Fmt(parts) => {
                let mut s = String::new();
                for p in parts {
                    match p {
                        FmtPart::Lit(t) => s.push_str(t),
                        FmtPart::Ex(e, prec) => {
                            let v = self.ev(e)?;
                            match (&v, prec) {
                                (Val::Num(n), Some(p)) => s.push_str(&format!("{:.*}", *p, n)),
                                _ => s.push_str(&show(&v)),
                            }
                        }
                    }
                }
                Val::Str(s)
            }
            Expr::Pipe(src, stages) => self.pipe(src, stages)?,
        })
    }

    pub(crate) fn call_user(&mut self, id: usize, av: Vec<Val>) -> Result<Val, String> {
        let (params, body) = { let f = &self.funcs[id]; (f.params.clone(), f.body.clone()) };
        if av.len() != params.len() { return Err(format!("this function takes {} value(s) but got {}", params.len(), av.len())); }
        if self.scopes.len() >= 40 { return Err("calls nested too deeply".into()); }
        let mut sc = HashMap::new();
        for (p, v) in params.into_iter().zip(av) { sc.insert(p, v); }
        self.scopes.push(sc);
        self.nest += 1;
        let saved = self.line;
        let r = self.exec_block(&body);
        self.nest -= 1;
        self.scopes.pop();
        self.line = saved;
        match r? {
            Flow::Give(v) => Ok(v),
            _ => Ok(Val::None),
        }
    }
}
