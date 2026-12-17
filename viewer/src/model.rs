//! The loaded checkpoint: tensors, the grid layout, loading from `.bin` / safetensors / PyTorch files,
//! and the table of named tensors that `tensor "glob"` selects from.

use std::rc::Rc;
use crate::formats;

pub(crate) const MAGIC: u32 = 0x52524E35;

pub(crate) const DEFAULT_DIL: [u32; 7] = [1, 2, 4, 8, 4, 2, 1];

/// Layer-0 input channels that actually carry data in the training pipeline:
/// 0..16 network features and 21..24 (baseline rgb the loss adds back). Others are never excited.
pub(crate) fn live_input(i: usize) -> bool { i < 16 || (21..24).contains(&i) }

/// Last layer: only the first 3 output channels (RGB correction) receive gradient.
pub(crate) const RGB_OUT: usize = 3;

pub(crate) struct Tensor { pub(crate) name: String, pub(crate) data: Vec<f32> }

pub(crate) struct Model {
    pub(crate) name: String,
    pub(crate) file_len: usize,
    pub(crate) step: Option<u32>,
    pub(crate) n: usize,
    pub(crate) tensors: Vec<Tensor>,
    pub(crate) cands: Vec<(usize, usize)>, // (layers, channels) that fit n
    pub(crate) sel: usize,
    pub(crate) nl: usize,
    pub(crate) c: usize,
    pub(crate) base: usize, // number of tensors that come from the file (1 or 4)
    pub(crate) orig: Vec<Vec<f32>>, // pristine copy of the file tensors (for diffing / revert)
    pub(crate) undo: Vec<Vec<Vec<f32>>>, // snapshots of the file tensors before each applied script
    pub(crate) src: Option<Rc<formats::Container>>, // Some for safetensors / PyTorch files (None = native .bin)
    pub(crate) pad: usize, // zero values appended so a foreign file fills the NL x C grid (dropped on save)
}

impl Model {
    pub(crate) fn sz(&self) -> usize { 9 * self.c * self.c + self.c }
    pub(crate) fn nw(&self) -> usize { 9 * self.c * self.c }
    pub(crate) fn layer(&self, t: usize, l: usize) -> &[f32] {
        let s = self.sz();
        &self.tensors[t].data[l * s..(l + 1) * s]
    }
    /// Recompute the derived read-only tensors (EMA drift, edits-vs-loaded).
    pub(crate) fn rebuild_extras(&mut self) {
        self.tensors.truncate(self.base);
        if self.base == 4 {
            let d: Vec<f32> = self.tensors[3].data.iter().zip(&self.tensors[0].data).map(|(e, w)| e - w).collect();
            self.tensors.push(Tensor { name: "EMA − raw (drift)".into(), data: d });
        }
        let e: Vec<f32> = (0..self.n).map(|k| {
            let dw = self.tensors[0].data[k] - self.orig[0][k];
            if dw != 0.0 { dw } else if self.base == 4 { self.tensors[3].data[k] - self.orig[3][k] } else { 0.0 }
        }).collect();
        self.tensors.push(Tensor { name: "Edits (current − loaded)".into(), data: e });
    }
    pub(crate) fn push_undo(&mut self) {
        let snap: Vec<Vec<f32>> = self.tensors[..self.base].iter().map(|t| t.data.clone()).collect();
        self.undo.push(snap);
        if self.undo.len() > 30 { self.undo.remove(0); }
    }
    pub(crate) fn apply(&mut self, data: Vec<Vec<f32>>) {
        for (t, d) in data.into_iter().enumerate() { self.tensors[t].data = d; }
        self.rebuild_extras();
    }
    pub(crate) fn to_bytes(&self) -> Vec<u8> {
        let mut o = Vec::new();
        if self.base == 4 {
            o.extend(MAGIC.to_le_bytes());
            o.extend(self.step.unwrap_or(0).to_le_bytes());
            o.extend((self.n as u32).to_le_bytes());
            for t in &self.tensors[..4] { for x in &t.data { o.extend(x.to_le_bytes()); } }
        } else {
            for x in &self.tensors[0].data { o.extend(x.to_le_bytes()); }
        }
        o
    }
}

impl Model {
    /// Serialise in the same container format the model was loaded from.
    pub(crate) fn encode(&self) -> Result<Vec<u8>, String> {
        match &self.src {
            Some(c) => c.to_bytes(&self.tensors[0].data),
            None => Ok(self.to_bytes()),
        }
    }
    /// File extension to offer when saving.
    pub(crate) fn save_ext(&self) -> &'static str {
        match &self.src { Some(c) => c.kind.ext(), None => "bin" }
    }
}

/// Build a `Model` from a safetensors / PyTorch container. All float tensors are laid
/// end to end as one f32 stream (weight before bias per layer, matching the viewer's
/// NL x (C*C*9 + C) layout, which is also PyTorch's Conv2d [out, in, 3, 3] order).
pub(crate) fn model_from_container(name: String, file_len: usize, c: formats::Container) -> Result<Model, String> {
    let mut flat = c.flatten();
    let real = flat.len();
    if real == 0 { return Err("no float data in file".into()); }
    let mut cands: Vec<(usize, usize)> = vec![];
    for ch in 1..=512usize {
        let sz = 9 * ch * ch + ch;
        if sz <= real && real % sz == 0 && real / sz <= 4096 { cands.push((real / sz, ch)); }
    }
    let mut pad = 0usize;
    if cands.is_empty() {
        // not a stack of 3x3 conv layers: view the stream as a padded grid so scripts still work
        let (nl, ch) = formats::padded_layout(real);
        let total = nl * (9 * ch * ch + ch);
        pad = total - real;
        flat.resize(total, 0.0);
        cands.push((nl, ch));
    }
    cands.sort_by_key(|&(nl, _)| (nl as i64 - 7).abs());
    let (nl, ch) = cands[0];
    let n = flat.len();
    let label = format!("Weights ({})", c.kind.label());
    let tensors = vec![Tensor { name: label, data: flat }];
    let orig = vec![tensors[0].data.clone()];
    let mut m = Model { name, file_len, step: None, n, tensors, cands, sel: 0, nl, c: ch, base: 1, orig, undo: vec![], src: Some(Rc::new(c)), pad };
    m.rebuild_extras();
    Ok(m)
}

pub(crate) fn parse_model(name: String, b: &[u8]) -> Result<Model, String> {
    // safetensors / torch zip are recognised by content, whatever the extension is
    if let Some(c) = formats::load(b.to_vec())? { return model_from_container(name, b.len(), c); }
    let rd = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
    let floats = |o: usize, n: usize| -> Vec<f32> {
        b[o..o + 4 * n].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    };
    let (step, n, tensors) = if b.len() >= 12 && rd(0) == MAGIC {
        let step = rd(4);
        let n = rd(8) as usize;
        let need = n.checked_mul(16).and_then(|x| x.checked_add(12)).ok_or("bad header")?;
        if b.len() != need {
            return Err(format!("header says n={n} (expects {need} bytes) but file is {} bytes", b.len()));
        }
        let names = ["Weights (raw)", "Adam m", "Adam v", "Weights (EMA, used for inference)"];
        let t: Vec<Tensor> = (0..4).map(|k| Tensor { name: names[k].into(), data: floats(12 + k * 4 * n, n) }).collect();
        (Some(step), n, t)
    } else if !b.is_empty() && b.len() % 4 == 0 {
        let n = b.len() / 4;
        (None, n, vec![Tensor { name: "Raw f32 array".into(), data: floats(0, n) }])
    } else {
        return Err("not a recognised model file (no RRN5 header and size is not a multiple of 4)".into());
    };
    let mut cands = vec![];
    for c in 1..=512usize {
        let sz = 9 * c * c + c;
        if sz <= n && n % sz == 0 { cands.push((n / sz, c)); }
    }
    if cands.is_empty() { return Err(format!("{n} floats don't fit NL*(9*C*C+C) for any channel count")); }
    cands.sort_by_key(|&(nl, _)| (nl as i64 - 7).abs());
    let (nl, c) = cands[0];
    let base = tensors.len();
    let orig = tensors.iter().map(|t| t.data.clone()).collect();
    let mut m = Model { name, file_len: b.len(), step, n, tensors, cands, sel: 0, nl, c, base, orig, undo: vec![], src: None, pad: 0 };
    m.rebuild_extras();
    Ok(m)
}

/// One named tensor inside the flat parameter stream (used by `tensor "glob"`).
#[derive(Clone)]
pub(crate) struct Span { pub(crate) name: String, pub(crate) start: usize, pub(crate) count: usize, pub(crate) shape: Vec<usize> }

impl Model {
    /// Named tensors in stream order. Foreign files use their real tensor names; a native
    /// checkpoint is presented as `layers.N.weight` / `layers.N.bias`.
    pub(crate) fn layout(&self) -> Vec<Span> {
        if let Some(c) = &self.src {
            let mut v = vec![];
            let mut at = 0usize;
            for s in &c.slots {
                v.push(Span { name: s.name.clone(), start: at, count: s.count, shape: s.shape.clone() });
                at += s.count;
            }
            v
        } else {
            let (nl, c, sz, nw) = (self.nl, self.c, self.sz(), self.nw());
            let mut v = vec![];
            for l in 0..nl {
                v.push(Span { name: format!("layers.{l}.weight"), start: l * sz, count: nw, shape: vec![c, c, 3, 3] });
                v.push(Span { name: format!("layers.{l}.bias"), start: l * sz + nw, count: c, shape: vec![c] });
            }
            v
        }
    }
}
