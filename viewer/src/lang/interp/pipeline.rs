//! Executing a pipe: source, stages and the frozen-selection rule.

use std::rc::Rc;
use crate::lang::ast::{Expr, Stage};
use crate::lang::interp::{Interp, Kind};
use crate::lang::select::{Action, Cond, CondKind};
use crate::lang::value::{Val, argn, show, tname, to_int, truthy};
use crate::stats::stats;

impl Interp {
    pub(crate) fn pipe(&mut self, src: &Expr, stages: &[Stage]) -> Result<Val, String> {
        let (t0, r0) = (self.target, self.rt);
        let r = self.pipe_inner(src, stages);
        self.target = t0;
        self.rt = r0;
        r
    }

    pub(crate) fn pipe_inner(&mut self, src: &Expr, stages: &[Stage]) -> Result<Val, String> {
        const PER_ERR: &str = "'per' must be followed by a read such as count, mean, rms or norm";
        let mut view = match self.ev(src)? {
            Val::View(s) => s,
            o => return Err(format!("the left side of '->' must be a weight path like /3/*/* or a variable holding one, not a {}", tname(&o))),
        };
        let mut result = Val::None;
        let mut got = false;
        let mut group: Option<u8> = None;
        for st in stages {
            if st.verb == "map" || st.verb == "keep" {
                if group.is_some() { return Err(PER_ERR.into()); }
                let e = &st.args[0];
                let mask = self.mask(&view);
                let rt = self.rt;
                if st.verb == "keep" {
                    let vals = self.eval_elems(e, &mask, rt)?;
                    let kept: Vec<usize> = mask.iter().zip(vals.iter()).filter(|(_, v)| truthy(v)).map(|(&x, _)| x).collect();
                    view.explicit = Some(Rc::new(kept));
                    view.conds.clear();
                } else {
                    let tg = self.targets();
                    let mut first = 0;
                    for (j, &t) in tg.iter().enumerate() {
                        let vals = self.eval_elems(e, &mask, t)?;
                        let mut cnt = 0;
                        for (k, &x) in mask.iter().enumerate() {
                            let nv = match &vals[k] {
                                Val::Num(n) => *n as f32,
                                Val::Bool(b) => *b as i32 as f32,
                                o => return Err(format!("map must produce numbers, got a {}", tname(o))),
                            };
                            if self.data[t][x] != nv { cnt += 1; }
                            self.data[t][x] = nv;
                        }
                        if j == 0 { first = cnt; }
                    }
                    result = Val::Num(first as f64);
                    self.kind = Kind::Changed;
                    got = true;
                }
                continue;
            }
            let mut av = vec![];
            for a in &st.args { av.push(self.ev(a)?); }
            let v = st.verb.as_str();
            match v {
                "small" => view.conds.push(Cond { kind: CondKind::Abs, less: true, val: argn(&av, 0, v)? as f32 }),
                "big" => view.conds.push(Cond { kind: CondKind::Abs, less: false, val: argn(&av, 0, v)? as f32 }),
                "pos" => view.conds.push(Cond { kind: CondKind::W, less: false, val: 0.0 }),
                "neg" => view.conds.push(Cond { kind: CondKind::W, less: true, val: 0.0 }),
                "weak" => view.conds.push(Cond { kind: CondKind::Norm, less: true, val: argn(&av, 0, v)? as f32 }),
                "strong" => view.conds.push(Cond { kind: CondKind::Norm, less: false, val: argn(&av, 0, v)? as f32 }),
                "where" => {
                    let kind = match av.first() { Some(Val::Str(k)) if k == "abs" => CondKind::Abs, Some(Val::Str(k)) if k == "w" => CondKind::W, _ => CondKind::Norm };
                    let less = matches!(av.get(1), Some(Val::Str(o)) if o == "<" || o == "<=");
                    view.conds.push(Cond { kind, less, val: argn(&av, 2, v)? as f32 });
                }
                "per" => {
                    group = Some(match av.first() {
                        Some(Val::Str(s)) if s == "layer" => 0u8,
                        Some(Val::Str(s)) if s == "out" => 1,
                        Some(Val::Str(s)) if s == "in" => 2,
                        Some(Val::Str(s)) if s == "kernel" => 3,
                        Some(Val::Str(s)) if s == "tensor" => 4,
                        Some(Val::Str(s)) if s == "row" => 5,
                        Some(Val::Str(s)) if s == "col" => 6,
                        _ => return Err("per layer | per out | per in | per kernel | per tensor | per row | per col".into()),
                    });
                }
                "count" | "mean" | "std" | "rms" | "min" | "max" | "norm" | "sum" | "absmean" | "vals" | "median" | "amax" | "sparsity" | "l1" | "since" | "quantile" => {
                    let snapn: Option<String> = if v == "since" {
                        Some(av.first().map(show).ok_or_else(|| "since needs a snapshot name:  since \"before\"".to_string())?)
                    } else { None };
                    let q = if v == "quantile" { argn(&av, 0, v)? } else { 0.5 };
                    if v == "quantile" && !(0.0..=1.0).contains(&q) { return Err("quantile needs a value between 0 and 1".into()); }
                    result = match group {
                        None => self.read_stat(v, &view, snapn.as_deref(), q)?,
                        Some(g) => {
                            let subs = self.group_views(&view, g)?;
                            let mut out = vec![];
                            for sv in subs { out.push(self.read_stat(v, &sv, snapn.as_deref(), q)?); }
                            Val::List(out)
                        }
                    };
                    self.kind = Kind::Stat;
                    got = true;
                }
                "show" => {
                    let vals = self.gather(&view)?;
                    let n = vals.len();
                    if n == 9 {
                        for r in 0..3 { self.say(format!("      {:+.4}  {:+.4}  {:+.4}", vals[r * 3], vals[r * 3 + 1], vals[r * 3 + 2])); }
                    } else if n == 0 {
                        self.say("      (empty selection)".into());
                    } else if n <= 12 {
                        self.say(format!("      [{}]", vals.iter().map(|x| format!("{x:+.4}")).collect::<Vec<_>>().join(" ")));
                    } else {
                        let s = stats(&vals);
                        self.say(format!("      {n} values   min {:+.4}   max {:+.4}   mean {:+.4}   rms {:.4}", s.min, s.max, s.mean, s.rms));
                    }
                    self.kind = Kind::Shown;
                    result = Val::None;
                    got = true;
                }
                "on" => {
                    self.target = match av.first() {
                        Some(Val::Str(s)) if s == "raw" => 0u8,
                        Some(Val::Str(s)) if s == "ema" => 1,
                        Some(Val::Str(s)) if s == "both" => 2,
                        _ => return Err("on raw | on ema | on both".into()),
                    };
                    if self.base == 1 && self.target != 0 { return Err("this file has no EMA weights".into()); }
                }
                "from" => {
                    self.rt = match av.first() {
                        Some(Val::Str(s)) if s == "raw" => 0usize,
                        Some(Val::Str(s)) if s == "ema" => 3,
                        _ => return Err("from raw | from ema".into()),
                    };
                    if self.base == 1 && self.rt != 0 { return Err("this file has no EMA weights".into()); }
                }
                "prune" => {
                    if group.is_some() { return Err(PER_ERR.into()); }
                    let frac = argn(&av, 0, v)?;
                    if !(0.0..=1.0).contains(&frac) { return Err("prune needs a fraction between 0 and 1 (0.3 = the smallest 30%)".into()); }
                    let mask = self.mask(&view);
                    let rt = self.rt;
                    let mut order: Vec<(f32, usize)> = mask.iter().map(|&x| (self.data[rt][x].abs(), x)).collect();
                    order.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                    let k = ((order.len() as f64) * frac).floor() as usize;
                    let mut sv = view.clone();
                    sv.explicit = Some(Rc::new(order.iter().take(k).map(|&(_, x)| x).collect::<Vec<usize>>()));
                    sv.conds.clear();
                    let n = self.do_op(&sv, &Action::Zero)?;
                    result = Val::Num(n as f64);
                    self.kind = Kind::Changed;
                    got = true;
                }
                "demean" | "standardize" => {
                    if group.is_some() { return Err(PER_ERR.into()); }
                    let fz = self.frozen(&view);
                    let vals = self.gather(&fz)?;
                    let s = stats(&vals);
                    let mut n = self.do_op(&fz, &Action::Add(-s.mean))?;
                    if v == "standardize" {
                        if s.std < 1e-12 { return Err("standardize: the selection has no spread".into()); }
                        n = self.do_op(&fz, &Action::Scale(1.0 / s.std))?;
                    }
                    result = Val::Num(n as f64);
                    self.kind = Kind::Changed;
                    got = true;
                }
                "describe" => {
                    let vals = self.gather(&view)?;
                    let s = stats(&vals);
                    let zeros = if vals.is_empty() { 0.0 } else { vals.iter().filter(|x| x.abs() < 1e-4).count() as f64 / vals.len() as f64 * 100.0 };
                    let amax = vals.iter().fold(0f32, |a, &b| a.max(b.abs()));
                    self.say(format!("      n {}   min {:+.4}   max {:+.4}   mean {:+.4}   std {:.4}   rms {:.4}   |w|max {:.4}   zeros {:.1}%", vals.len(), s.min, s.max, s.mean, s.std, s.rms, amax, zeros));
                    self.kind = Kind::Shown;
                    result = Val::None;
                    got = true;
                }
                "hist" => {
                    let bins = if av.is_empty() { 12 } else { to_int(&av[0])?.clamp(2, 60) as usize };
                    let vals = self.gather(&view)?;
                    if vals.is_empty() {
                        self.say("      (empty selection)".into());
                    } else {
                        let mn = vals.iter().cloned().fold(f32::INFINITY, f32::min);
                        let mx = vals.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                        let w = ((mx - mn).max(1e-12)) / bins as f32;
                        let mut counts = vec![0usize; bins];
                        for &x in &vals { counts[(((x - mn) / w) as usize).min(bins - 1)] += 1; }
                        let top = counts.iter().cloned().max().unwrap_or(1).max(1);
                        for (b, &cn) in counts.iter().enumerate() {
                            let bar = "█".repeat(cn * 32 / top);
                            self.say(format!("      {:+.4}  {}  {}", mn + b as f32 * w, bar, cn));
                        }
                    }
                    self.kind = Kind::Shown;
                    result = Val::None;
                    got = true;
                }
                "grid" => {
                    if view.bias || view.explicit.is_some() { return Err("grid works on kernels: use a path like /3/*/*".into()); }
                    let l = (0..self.nl).find(|&l| view.layers.has(l)).ok_or_else(|| "grid: no layer selected".to_string())?;
                    let outs: Vec<usize> = (0..self.c).filter(|&o| view.outs.has(o)).collect();
                    let ins: Vec<usize> = (0..self.c).filter(|&i| view.ins.has(i)).collect();
                    if outs.len() > 64 || ins.len() > 64 { return Err("grid is limited to 64 x 64 channels".into()); }
                    let mut lines = vec![];
                    {
                        let d = &self.data[self.rt];
                        let (base, c) = (l * self.sz, self.c);
                        let norm = |o: usize, i: usize| -> f32 {
                            let b = base + (o * c + i) * 9;
                            d[b..b + 9].iter().map(|x| x * x).sum::<f32>().sqrt()
                        };
                        let mut mx = 1e-12f32;
                        for &o in &outs { for &i in &ins { mx = mx.max(norm(o, i)); } }
                        let shades = ['·', '░', '▒', '▓', '█'];
                        lines.push(format!("      layer {l}: rows = out-channel, columns = in-channel, shade = kernel norm (max {mx:.3})"));
                        for &o in &outs {
                            let row: String = ins.iter().map(|&i| shades[((norm(o, i) / mx * 4.0).round() as usize).min(4)]).collect();
                            lines.push(format!("      {o:>3} {row}"));
                        }
                    }
                    for ln in lines { self.say(ln); }
                    self.kind = Kind::Shown;
                    result = Val::None;
                    got = true;
                }
                "copy" | "mix" => {
                    if group.is_some() { return Err(PER_ERR.into()); }
                    let other = match av.first() { Some(Val::View(s)) => s.clone(), _ => return Err(format!("{v} needs a weight path:  {v} /1/2/*")) };
                    let t = if v == "mix" { argn(&av, 1, v)? as f32 } else { 1.0 };
                    if !(0.0..=1.0).contains(&t) { return Err("mix needs a blend between 0 and 1".into()); }
                    let n = self.copy_from(&view, &other, t)?;
                    result = Val::Num(n as f64);
                    self.kind = Kind::Changed;
                    got = true;
                }
                "rescale" => {
                    if group.is_some() { return Err(PER_ERR.into()); }
                    let tgt = argn(&av, 0, v)?;
                    let vals = self.gather(&view)?;
                    let s = stats(&vals);
                    if (s.rms as f64) < 1e-12 { return Err("rescale: the selection is all zeros".into()); }
                    let fz = self.frozen(&view);
                    let n = self.do_op(&fz, &Action::Scale((tgt / s.rms as f64) as f32))?;
                    result = Val::Num(n as f64);
                    self.kind = Kind::Changed;
                    got = true;
                }
                _ => {
                    if group.is_some() { return Err(PER_ERR.into()); }
                    let op = Self::verb_op(v, &av)?;
                    let n = self.do_op(&view, &op)?;
                    result = Val::Num(n as f64);
                    self.kind = Kind::Changed;
                    got = true;
                }
            }
        }
        if got { Ok(result) } else { Ok(Val::View(view)) }
    }
}
