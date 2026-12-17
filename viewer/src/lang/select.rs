//! Selections: which weights an address, filter or `keep` chooses, and the actions that can be applied to them.

use std::rc::Rc;

#[derive(Clone)]
pub(crate) struct Ranges(pub(crate) Option<Vec<(usize, usize)>>);

impl Ranges {
    pub(crate) fn has(&self, x: usize) -> bool {
        match &self.0 { None => true, Some(v) => v.iter().any(|&(a, b)| x >= a && x <= b) }
    }
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum CondKind { W, Abs, Norm }

#[derive(Clone, Copy)]
pub(crate) struct Cond { pub(crate) kind: CondKind, pub(crate) less: bool, pub(crate) val: f32 }

#[derive(Clone)]
pub(crate) struct Sel { pub(crate) layers: Ranges, pub(crate) outs: Ranges, pub(crate) ins: Ranges, pub(crate) taps: Vec<usize>, pub(crate) bias: bool, pub(crate) conds: Vec<Cond>, pub(crate) explicit: Option<Rc<Vec<usize>>> }

impl Default for Sel {
    fn default() -> Self { Sel { layers: Ranges(None), outs: Ranges(None), ins: Ranges(None), taps: (0..9).collect(), bias: false, conds: vec![], explicit: None } }
}

#[derive(Clone)]
pub(crate) enum Action { Set(f32), Scale(f32), Add(f32), Clamp(f32, f32), Zero, Noise(f32), Quantize(f32), Random(f32), Reorder(Vec<usize>), TopK(usize), Smooth(f32), Rot(u8), Transpose, Kernel([f32; 9]), Normalize(f32), Flip(bool), Swap(usize, usize), ResetAdam }

pub(crate) fn validate(s: &Sel) -> Result<(), String> {
    if s.bias && s.conds.iter().any(|c| c.kind == CondKind::Norm) { return Err("weak/strong filters can't be used on biases".into()); }
    Ok(())
}

pub(crate) fn cond_ok(cs: &[Cond], d: &[f32], idx: usize, sz: usize, nw: usize) -> bool {
    for cd in cs {
        let v = match cd.kind {
            CondKind::W => d[idx],
            CondKind::Abs => d[idx].abs(),
            CondKind::Norm => {
                let rel = idx % sz;
                if rel >= nw { continue; }
                let kb = (idx / sz) * sz + rel / 9 * 9;
                d[kb..kb + 9].iter().map(|x| x * x).sum::<f32>().sqrt()
            }
        };
        let ok = if cd.less { v < cd.val } else { v > cd.val };
        if !ok { return false; }
    }
    true
}

pub(crate) fn sel_idx(nl: usize, c: usize, s: &Sel) -> Vec<usize> {
    if let Some(e) = &s.explicit { return e.as_ref().clone(); }
    let (nw, sz) = (9 * c * c, 9 * c * c + c);
    let mut v = vec![];
    for l in 0..nl {
        if !s.layers.has(l) { continue; }
        for o in 0..c {
            if !s.outs.has(o) { continue; }
            if s.bias { v.push(l * sz + nw + o); continue; }
            for i in 0..c {
                if !s.ins.has(i) { continue; }
                for &k in &s.taps { v.push(l * sz + (o * c + i) * 9 + k); }
            }
        }
    }
    v
}

pub(crate) fn sel_kernels(nl: usize, c: usize, s: &Sel, d: &[f32]) -> Result<Vec<usize>, String> {
    if s.bias { return Err("kernel actions (set <kernel>, unit, flip, ...) can't target /bias".into()); }
    if s.explicit.is_some() { return Err("kernel actions can't follow 'keep' or 'prune'; use weak/strong filters instead".into()); }
    if s.conds.iter().any(|cd| cd.kind != CondKind::Norm) { return Err("kernel actions only work with weak/strong filters".into()); }
    let (nw, sz) = (9 * c * c, 9 * c * c + c);
    let mut v = vec![];
    for l in 0..nl {
        if !s.layers.has(l) { continue; }
        for o in 0..c {
            if !s.outs.has(o) { continue; }
            for i in 0..c {
                if !s.ins.has(i) { continue; }
                let kb = l * sz + (o * c + i) * 9;
                if cond_ok(&s.conds, d, kb, sz, nw) { v.push(kb); }
            }
        }
    }
    Ok(v)
}
