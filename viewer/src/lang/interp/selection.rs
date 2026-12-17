//! Turning a selection into concrete indices, freezing it at pipe start, and grouping it for `per`.

use std::rc::Rc;
use crate::lang::ast::Expr;
use crate::lang::interp::Interp;
use crate::lang::patterns::{loc_of, name_matches, norm_patterns};
use crate::lang::select::{Ranges, Sel, cond_ok, sel_idx, validate};
use crate::lang::value::Val;

impl Interp {
    pub(crate) fn targets(&self) -> Vec<usize> {
        match self.target { 0 => vec![0], 1 => vec![3], _ => if self.base == 4 { vec![0, 3] } else { vec![0] } }
    }

    pub(crate) fn mask(&self, sel: &Sel) -> Vec<usize> {
        sel_idx(self.nl, self.c, sel).into_iter().filter(|&x| cond_ok(&sel.conds, &self.data[self.rt], x, self.sz, self.nw)).collect()
    }

    pub(crate) fn gather(&self, sel: &Sel) -> Result<Vec<f32>, String> {
        validate(sel)?;
        Ok(self.mask(sel).into_iter().map(|x| self.data[self.rt][x]).collect())
    }

    pub(crate) fn tensor_hits(&self, pat: &str) -> Vec<usize> {
        let pats = norm_patterns(pat);
        self.layout.iter().enumerate()
            .filter(|(_, s)| pats.iter().any(|p| name_matches(p, &s.name)))
            .map(|(i, _)| i).collect()
    }

    pub(crate) fn frozen(&self, view: &Sel) -> Sel {
        let mut sv = view.clone();
        sv.explicit = Some(Rc::new(self.mask(view)));
        sv.conds.clear();
        sv
    }

    /// Evaluates an expression once per selected weight with $w $layer $out $in $tap set.
    pub(crate) fn eval_elems(&mut self, e: &Expr, mask: &[usize], t: usize) -> Result<Vec<Val>, String> {
        let (nw, sz, c) = (self.nw, self.sz, self.c);
        let base = self.scopes.last().cloned().unwrap_or_default();
        self.scopes.push(base);
        let mut out = Vec::with_capacity(mask.len());
        for &x in mask {
            let l = x / sz;
            let rel = x % sz;
            let (o, i, tp): (f64, f64, f64) = if rel >= nw { ((rel - nw) as f64, -1.0, -1.0) } else { ((rel / 9 / c) as f64, ((rel / 9) % c) as f64, (rel % 9) as f64) };
            let w = self.data[t][x] as f64;
            if let Some(sc) = self.scopes.last_mut() {
                sc.insert("w".to_string(), Val::Num(w));
                sc.insert("layer".to_string(), Val::Num(l as f64));
                sc.insert("out".to_string(), Val::Num(o));
                sc.insert("in".to_string(), Val::Num(i));
                sc.insert("tap".to_string(), Val::Num(tp));
            }
            if let Some((k, r, cc)) = loc_of(&self.layout, x) {
                if let Some(sc) = self.scopes.last_mut() {
                    sc.insert("row".to_string(), Val::Num(r as f64));
                    sc.insert("col".to_string(), Val::Num(cc as f64));
                    sc.insert("name".to_string(), Val::Str(self.layout[k].name.clone()));
                    sc.insert("index".to_string(), Val::Num((x - self.layout[k].start) as f64));
                }
            }
            match self.ev(e) {
                Ok(v) => out.push(v),
                Err(er) => { self.scopes.pop(); return Err(er); }
            }
        }
        self.scopes.pop();
        Ok(out)
    }

    pub(crate) fn group_views(&self, view: &Sel, g: u8) -> Result<Vec<Sel>, String> {
        let (nw, sz, c) = (self.nw, self.sz, self.c);
        let mut subs = vec![];
        if g >= 4 {
            let Some(ex) = &view.explicit else { return Err("per tensor / per row / per col need a tensor selection:  tensor \"*.q_proj.weight\" -> per row -> norm".into()) };
            let mut groups: std::collections::BTreeMap<(usize, usize), Vec<usize>> = Default::default();
            for &x in ex.iter() {
                if let Some((k, r, cc)) = loc_of(&self.layout, x) {
                    let key = match g { 4 => (k, 0), 5 => (k, r), _ => (k, cc) };
                    groups.entry(key).or_default().push(x);
                }
            }
            for (_, idx) in groups { let mut sv = view.clone(); sv.explicit = Some(Rc::new(idx)); subs.push(sv); }
            return Ok(subs);
        }
        if let Some(ex) = &view.explicit {
            let mut groups: std::collections::BTreeMap<(usize, usize), Vec<usize>> = Default::default();
            for &x in ex.iter() {
                let l = x / sz;
                let rel = x % sz;
                let (o, i) = if rel >= nw { (rel - nw, 0) } else { (rel / 9 / c, (rel / 9) % c) };
                let key = match g { 0 => (l, 0), 1 => (o, 0), 2 => (i, 0), _ => (o, i) };
                groups.entry(key).or_default().push(x);
            }
            for (_, idx) in groups { let mut sv = view.clone(); sv.explicit = Some(Rc::new(idx)); subs.push(sv); }
            return Ok(subs);
        }
        let layers: Vec<usize> = (0..self.nl).filter(|&l| view.layers.has(l)).collect();
        let outs: Vec<usize> = (0..c).filter(|&o| view.outs.has(o)).collect();
        let ins: Vec<usize> = (0..c).filter(|&i| view.ins.has(i)).collect();
        match g {
            0 => { for &l in &layers { let mut sv = view.clone(); sv.layers = Ranges(Some(vec![(l, l)])); subs.push(sv); } }
            1 => { for &o in &outs { let mut sv = view.clone(); sv.outs = Ranges(Some(vec![(o, o)])); subs.push(sv); } }
            2 => { for &i in &ins { let mut sv = view.clone(); sv.ins = Ranges(Some(vec![(i, i)])); subs.push(sv); } }
            _ => {
                for &o in &outs { for &i in &ins {
                    let mut sv = view.clone();
                    sv.outs = Ranges(Some(vec![(o, o)]));
                    sv.ins = Ranges(Some(vec![(i, i)]));
                    subs.push(sv);
                } }
            }
        }
        Ok(subs)
    }
}
