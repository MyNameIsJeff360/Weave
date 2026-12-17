//! Built-in functions (math, lists, text, `tensor`, `tensors`, `shape`).

use std::rc::Rc;
use crate::lang::edit::{gauss, h32};
use crate::lang::interp::Interp;
use crate::lang::select::Sel;
use crate::lang::value::{Val, argn, idx_of, nums_of, show, to_int, truthy, veq};

impl Interp {
    pub(crate) fn builtin(&mut self, n: &str, av: Vec<Val>) -> Result<Val, String> {
        match n {
            "len" => match av.first() {
                Some(Val::List(l)) => Ok(Val::Num(l.len() as f64)),
                Some(Val::Str(s)) => Ok(Val::Num(s.chars().count() as f64)),
                Some(Val::View(s)) => Ok(Val::Num(self.mask(s).len() as f64)),
                _ => Err("len() needs a list, text or weight selection".into()),
            },
            "at" => match av.first() {
                Some(Val::List(l)) => {
                    let i = av.get(1).ok_or_else(|| "at(list, index)".to_string())?;
                    let k = idx_of(i, l.len(), "list index")?;
                    Ok(l[k].clone())
                }
                _ => Err("at(list, index)".into()),
            },
            "has" => match (av.first(), av.get(1)) {
                (Some(Val::List(l)), Some(x)) => Ok(Val::Bool(l.iter().any(|y| veq(x, y)))),
                _ => Err("has(list, value)".into()),
            },
            "abs" | "sqrt" | "exp" | "log" | "floor" | "ceil" | "sin" | "cos" | "int" | "tanh" => {
                let x = argn(&av, 0, n)?;
                Ok(Val::Num(match n {
                    "abs" => x.abs(),
                    "sqrt" => { if x < 0.0 { return Err("sqrt of a negative number".into()); } x.sqrt() }
                    "exp" => x.exp(),
                    "log" => { if x <= 0.0 { return Err("log needs a positive number".into()); } x.ln() }
                    "floor" => x.floor(),
                    "ceil" => x.ceil(),
                    "sin" => x.sin(),
                    "cos" => x.cos(),
                    "tanh" => x.tanh(),
                    _ => x.trunc(),
                }))
            }
            "round" => {
                let x = argn(&av, 0, n)?;
                let nd = if av.len() > 1 { to_int(&av[1])? } else { 0 };
                let p = 10f64.powi(nd as i32);
                Ok(Val::Num((x * p).round() / p))
            }
            "min" | "max" => {
                let v = nums_of(&av)?;
                if v.is_empty() { return Err(format!("{n}() of nothing")); }
                Ok(Val::Num(if n == "min" { v.iter().cloned().fold(f64::INFINITY, f64::min) } else { v.iter().cloned().fold(f64::NEG_INFINITY, f64::max) }))
            }
            "sum" => Ok(Val::Num(nums_of(&av)?.iter().sum())),
            "sorted" => {
                let mut v = nums_of(&av)?;
                v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                Ok(Val::List(v.into_iter().map(Val::Num).collect()))
            }
            "argmax" | "argmin" => {
                let v = nums_of(&av)?;
                if v.is_empty() { return Err(format!("{n}() of nothing")); }
                let mut best = 0;
                for (i, x) in v.iter().enumerate() {
                    if (n == "argmax" && *x > v[best]) || (n == "argmin" && *x < v[best]) { best = i; }
                }
                Ok(Val::Num(best as f64))
            }
            "argsort" => {
                let v = nums_of(&av)?;
                let mut ix: Vec<usize> = (0..v.len()).collect();
                ix.sort_by(|&a, &b| v[a].partial_cmp(&v[b]).unwrap_or(std::cmp::Ordering::Equal));
                Ok(Val::List(ix.into_iter().map(|i| Val::Num(i as f64)).collect()))
            }
            "join" => match (av.first(), av.get(1)) {
                (Some(Val::List(l)), sep) => {
                    let sp = match sep { Some(x) => show(x), None => " ".to_string() };
                    Ok(Val::Str(l.iter().map(show).collect::<Vec<_>>().join(&sp)))
                }
                _ => Err("join(list, separator)".into()),
            },
            "pick" => {
                if av.len() != 3 { return Err("pick(condition, a, b)".into()); }
                Ok(if truthy(&av[0]) { av[1].clone() } else { av[2].clone() })
            }
            "pad" => {
                let t = av.first().map(show).unwrap_or_default();
                let w = to_int(av.get(1).ok_or_else(|| "pad(value, width)".to_string())?)?;
                let n = w.unsigned_abs() as usize;
                let len = t.chars().count();
                let fill = " ".repeat(n.saturating_sub(len));
                Ok(Val::Str(if w >= 0 { format!("{fill}{t}") } else { format!("{t}{fill}") }))
            }
            "bars" => {
                let v = nums_of(&av)?;
                if v.is_empty() { return Ok(Val::Str(String::new())); }
                let mn = v.iter().cloned().fold(f64::INFINITY, f64::min);
                let mx = v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let chs: Vec<char> = "▁▂▃▄▅▆▇█".chars().collect();
                let r = (mx - mn).max(1e-12);
                Ok(Val::Str(v.iter().map(|x| chs[(((x - mn) / r) * 7.0).round() as usize]).collect()))
            }
            "pow" => Ok(Val::Num(argn(&av, 0, n)?.powf(argn(&av, 1, n)?))),
            "avg" => {
                let v = nums_of(&av)?;
                if v.is_empty() { return Err("avg() of nothing".into()); }
                Ok(Val::Num(v.iter().sum::<f64>() / v.len() as f64))
            }
            "push" => match (av.first(), av.get(1)) {
                (Some(Val::List(l)), Some(x)) => { let mut v = l.clone(); v.push(x.clone()); Ok(Val::List(v)) }
                _ => Err("push(list, value)".into()),
            },
            "reverse" => match av.first() {
                Some(Val::List(l)) => { let mut v = l.clone(); v.reverse(); Ok(Val::List(v)) }
                _ => Err("reverse(list)".into()),
            },
            "first" | "last" => match av.first() {
                Some(Val::List(l)) if !l.is_empty() => Ok(if n == "first" { l[0].clone() } else { l[l.len() - 1].clone() }),
                _ => Err(format!("{n}(list) needs a non-empty list")),
            },
            "slice" => match (av.first(), av.get(1), av.get(2)) {
                (Some(Val::List(l)), Some(a), Some(b)) => {
                    let (lo, hi) = (idx_of(a, l.len(), "slice start")?, idx_of(b, l.len(), "slice end")?);
                    Ok(Val::List(if hi < lo { vec![] } else { l[lo..=hi].to_vec() }))
                }
                _ => Err("slice(list, from, to)  (inclusive)".into()),
            },
            "clamp" => {
                let (x, lo, hi) = (argn(&av, 0, n)?, argn(&av, 1, n)?, argn(&av, 2, n)?);
                if !(lo <= hi) { return Err("clamp(x, lo, hi) needs lo <= hi".into()); }
                Ok(Val::Num(x.clamp(lo, hi)))
            }
            "sign" => { let x = argn(&av, 0, n)?; Ok(Val::Num(if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { 0.0 })) }
            "tensor" => {
                let pats: Vec<String> = match av.first() {
                    Some(Val::Str(s)) => vec![s.clone()],
                    Some(Val::List(l)) => l.iter().map(show).collect(),
                    _ => return Err("tensor \"pattern\"   e.g.  tensor \"*.mlp.down_proj.weight\"".into()),
                };
                if self.layout.is_empty() { return Err("no model is loaded (use import \"path\" first)".into()); }
                let mut take = vec![false; self.layout.len()];
                for p in &pats { for h in self.tensor_hits(p) { take[h] = true; } }
                let mut idx: Vec<usize> = vec![];
                for (k, t) in take.iter().enumerate() { if *t { let s = &self.layout[k]; idx.extend(s.start..s.start + s.count); } }
                if idx.is_empty() {
                    return Err(format!("no tensor matches \"{}\"  (names look like \"{}\"; list them with  say tensors(\"*\"))", pats.join("\", \""), self.layout[0].name));
                }
                let mut sel = Sel::default();
                sel.explicit = Some(Rc::new(idx));
                Ok(Val::View(sel))
            }
            "tensors" => {
                let pat = match av.first() { Some(v) => show(v), None => "*".to_string() };
                Ok(Val::List(self.tensor_hits(&pat).into_iter().map(|k| Val::Str(self.layout[k].name.clone())).collect()))
            }
            "shape" => {
                let name = show(av.first().ok_or_else(|| "shape(\"tensor.name\")".to_string())?);
                let hits = self.tensor_hits(&name);
                match hits.first() {
                    Some(&k) => Ok(Val::List(self.layout[k].shape.iter().map(|&d| Val::Num(d as f64)).collect())),
                    None => Err(format!("no tensor matches \"{name}\"")),
                }
            }
            "seed" => { self.rng = (argn(&av, 0, n)? as i64 as u32).wrapping_mul(2654435761); Ok(Val::None) }
            "str" => Ok(Val::Str(av.first().map(show).unwrap_or_default())),
            "kernel" => Ok(Val::Kernel(Self::kernel_from(&av, "kernel")?)),
            "rand" => { self.rng = self.rng.wrapping_add(1); Ok(Val::Num((h32(self.rng.wrapping_mul(0x9E3779B9)) >> 8) as f64 / 16777216.0)) }
            "randn" => { self.rng = self.rng.wrapping_add(1); Ok(Val::Num(gauss(self.rng.wrapping_mul(0x9E3779B9)) as f64)) }
            _ => Err(format!("unknown function '{n}()' (define one with  to {n} a b {{ ... }})")),
        }
    }
}
