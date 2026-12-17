//! Applying actions (zero, scale, prune, quantize, kernel and structure edits) to a frozen selection.

use crate::lang::edit::{apply_elem, apply_kern, apply_perm, preset, swap_ch};
use crate::lang::interp::Interp;
use crate::lang::select::{Action, Sel, sel_idx, sel_kernels, validate};
use crate::lang::value::{Val, argn, to_int};

impl Interp {
    pub(crate) fn do_op(&mut self, sel: &Sel, op: &Action) -> Result<usize, String> {
        validate(sel)?;
        self.opn = self.opn.wrapping_add(1);
        let seed = (self.line as u32).wrapping_mul(7919).wrapping_add(self.opn);
        let (nl, c, sz, base) = (self.nl, self.c, self.sz, self.base);
        let tg = self.targets();
        match op {
            Action::Swap(a, b) => {
                if *a >= c || *b >= c || a == b { return Err(format!("swap needs two different channels below {c}")); }
                let mut ls = 0;
                for l in 0..nl.saturating_sub(1) {
                    if !sel.layers.has(l) { continue; }
                    for t in 0..base { swap_ch(&mut self.data[t], c, sz, l, *a, *b); }
                    ls += 1;
                }
                Ok(ls)
            }
            Action::Reorder(perm) => {
                let mut seen = vec![false; c];
                if perm.len() != c || perm.iter().any(|&p| { if p >= c || seen[p] { true } else { seen[p] = true; false } }) {
                    return Err(format!("reorder needs a permutation of 0..{} (every channel exactly once)", c - 1));
                }
                let mut ls = 0;
                for l in 0..nl.saturating_sub(1) {
                    if !sel.layers.has(l) { continue; }
                    for t in 0..base { apply_perm(&mut self.data[t], c, sz, l, perm); }
                    ls += 1;
                }
                Ok(ls)
            }
            Action::ResetAdam => {
                if base != 4 { return Err("no Adam state in this file".into()); }
                if !sel.conds.is_empty() { return Err("forget doesn't support filters".into()); }
                let idx = sel_idx(nl, c, sel);
                let mut cnt = 0;
                for t in [1usize, 2] { for &x in &idx { if self.data[t][x] != 0.0 { cnt += 1; } self.data[t][x] = 0.0; } }
                Ok(cnt)
            }
            Action::Kernel(_) | Action::Normalize(_) | Action::Flip(_) | Action::TopK(_) | Action::Smooth(_) | Action::Rot(_) | Action::Transpose => {
                let kb = sel_kernels(nl, c, sel, &self.data[self.rt])?;
                let mut first = 0;
                for (j, &t) in tg.iter().enumerate() {
                    let cnt = apply_kern(&mut self.data[t], &kb, op);
                    if j == 0 { first = cnt; }
                }
                Ok(first)
            }
            _ => {
                let mask = self.mask(sel);
                let mut first = 0;
                for (j, &t) in tg.iter().enumerate() {
                    let cnt = apply_elem(&mut self.data[t], &mask, op, seed);
                    if j == 0 { first = cnt; }
                }
                Ok(first)
            }
        }
    }

    pub(crate) fn copy_from(&mut self, dst: &Sel, src: &Sel, mixf: f32) -> Result<usize, String> {
        validate(dst)?;
        validate(src)?;
        let a = self.mask(dst);
        let b = self.mask(src);
        if a.len() != b.len() { return Err(format!("the two selections differ in size ({} vs {} values)", a.len(), b.len())); }
        let mut first = 0;
        for (j, &t) in self.targets().iter().enumerate() {
            let vals: Vec<f32> = b.iter().map(|&x| self.data[t][x]).collect();
            let mut cnt = 0;
            for (k, &x) in a.iter().enumerate() {
                let old = self.data[t][x];
                let nv = if mixf >= 1.0 { vals[k] } else { old * (1.0 - mixf) + vals[k] * mixf };
                if nv != old { cnt += 1; }
                self.data[t][x] = nv;
            }
            if j == 0 { first = cnt; }
        }
        Ok(first)
    }

    pub(crate) fn kernel_from(av: &[Val], verb: &str) -> Result<[f32; 9], String> {
        let g = if av.len() > 1 { argn(av, 1, verb)? as f32 } else { 1.0 };
        match av.first() {
            Some(Val::Kernel(k)) => Ok(k.map(|x| x * g)),
            Some(Val::Str(s)) => {
                let p = preset(&s.to_lowercase()).ok_or_else(|| format!("unknown kernel '{s}' (identity box gauss sobelx sobely laplacian sharpen edge)"))?;
                Ok(p.map(|x| x * g))
            }
            Some(Val::List(l)) => {
                if l.len() != 9 { return Err("a kernel list needs exactly 9 numbers".into()); }
                let mut k = [0f32; 9];
                for (j, x) in l.iter().enumerate() {
                    match x { Val::Num(v) => k[j] = *v as f32 * g, _ => return Err("a kernel list must contain only numbers".into()) }
                }
                Ok(k)
            }
            _ => Err(format!("'{verb}' needs a kernel name or 9 numbers")),
        }
    }

    pub(crate) fn verb_op(verb: &str, av: &[Val]) -> Result<Action, String> {
        Ok(match verb {
            "zero" => Action::Zero,
            "set" | "=" => match av.first() {
                Some(Val::Num(x)) => Action::Set(*x as f32),
                _ => Action::Kernel(Self::kernel_from(av, verb)?),
            },
            "scale" | "*" => Action::Scale(argn(av, 0, verb)? as f32),
            "add" | "+" => Action::Add(argn(av, 0, verb)? as f32),
            "-" => Action::Add(-(argn(av, 0, verb)? as f32)),
            "/" => {
                let x = argn(av, 0, verb)?;
                if x == 0.0 { return Err("division by zero".into()); }
                Action::Scale((1.0 / x) as f32)
            }
            "clamp" => {
                let (lo, hi) = (argn(av, 0, verb)? as f32, argn(av, 1, verb)? as f32);
                if !(lo <= hi) { return Err("clamp needs lo <= hi".into()); }
                Action::Clamp(lo, hi)
            }
            "noise" => Action::Noise(argn(av, 0, verb)? as f32),
            "topk" => {
                let n = to_int(av.first().ok_or_else(|| "topk needs a count:  topk 3".to_string())?)?;
                if !(0..=9).contains(&n) { return Err("topk needs a count between 0 and 9".into()); }
                Action::TopK(n as usize)
            }
            "smooth" => {
                let t = argn(av, 0, verb)? as f32;
                if !(0.0..=1.0).contains(&t) { return Err("smooth needs a blend between 0 and 1".into()); }
                Action::Smooth(t)
            }
            "rot" => {
                let d = if av.is_empty() { 90 } else { to_int(&av[0])? };
                if d % 90 != 0 { return Err("rot needs 90, 180 or 270".into()); }
                Action::Rot((d / 90).rem_euclid(4) as u8)
            }
            "transpose" => Action::Transpose,
            "reorder" => match av.first() {
                Some(Val::List(l)) => {
                    let mut p = vec![];
                    for x in l { let n = to_int(x)?; if n < 0 { return Err("reorder needs channel numbers >= 0".into()); } p.push(n as usize); }
                    Action::Reorder(p)
                }
                _ => return Err("reorder needs a list of every channel:  reorder [2 0 1 ...]".into()),
            },
            "quantize" => {
                let s = argn(av, 0, verb)? as f32;
                if s <= 0.0 { return Err("quantize needs a step above 0".into()); }
                Action::Quantize(s)
            }
            "randomize" => Action::Random(argn(av, 0, verb)? as f32),
            "unit" => Action::Normalize(if av.is_empty() { 1.0 } else { argn(av, 0, verb)? as f32 }),
            "flip" => match av.first() {
                None => Action::Flip(true),
                Some(Val::Str(s)) if s == "x" => Action::Flip(true),
                Some(Val::Str(s)) if s == "y" => Action::Flip(false),
                _ => return Err("flip x   or   flip y".into()),
            },
            "swap" => {
                let a = av.first().ok_or_else(|| "swap needs two channels:  swap 3 9".to_string())?;
                let b = av.get(1).ok_or_else(|| "swap needs two channels:  swap 3 9".to_string())?;
                let (a, b) = (to_int(a)?, to_int(b)?);
                if a < 0 || b < 0 { return Err("swap channels must be 0 or more".into()); }
                Action::Swap(a as usize, b as usize)
            }
            "forget" => Action::ResetAdam,
            other => return Err(format!("unknown action or filter '{other}'  (actions: zero set scale add clamp noise randomize quantize rescale demean standardize prune map unit flip rot transpose smooth topk swap reorder copy mix forget · filters: small big pos neg weak strong where keep · reads: count mean std rms min max norm sum absmean median amax sparsity l1 quantile vals since · printing: show describe hist grid · other: per on from)")),
        })
    }
}
