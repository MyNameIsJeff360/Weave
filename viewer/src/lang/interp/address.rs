//! Resolving `/layer/out/in/tap` paths and their parts into selections.

use crate::lang::interp::Interp;
use crate::lang::select::{Ranges, Sel};
use crate::lang::value::{Val, idx_of, tap_name};

impl Interp {
    pub(crate) fn seg_num(&self, s: &str, len: usize, what: &str) -> Result<usize, String> {
        let v = if let Some(name) = s.strip_prefix('$') {
            self.lookup(name)?
        } else {
            Val::Num(s.parse::<f64>().map_err(|_| format!("'{s}' isn't a number or $variable (in the {what} part of a path)"))?)
        };
        idx_of(&v, len, what)
    }

    pub(crate) fn part_range(&self, part: &str, len: usize, what: &str) -> Result<(usize, usize), String> {
        if part == "*" { return Ok((0, len.saturating_sub(1))); }
        if let Some((a, b)) = part.split_once("..") {
            let (lo, hi) = (self.seg_num(a, len, what)?, self.seg_num(b, len, what)?);
            if hi < lo { return Err(format!("range {part} runs backwards")); }
            return Ok((lo, hi));
        }
        let n = self.seg_num(part, len, what)?;
        Ok((n, n))
    }

    pub(crate) fn seg_rg(&self, x: &str, len: usize, what: &str) -> Result<Ranges, String> {
        if x == "*" { return Ok(Ranges(None)); }
        let mut v = vec![];
        for part in x.split(',') { v.push(self.part_range(part, len, what)?); }
        Ok(Ranges(Some(v)))
    }

    pub(crate) fn path_view(&self, p: &str) -> Result<Sel, String> {
        if self.base == 0 { return Err("no model loaded yet — start the script with  import \"path\\to\\model.bin\"".into()); }
        let segs: Vec<&str> = p.split('/').filter(|s| !s.is_empty()).collect();
        if segs.len() > 4 { return Err(format!("path {p} has too many parts (max: /layer/out/in/tap)")); }
        let mut s = Sel::default();
        if let Some(x) = segs.first() { s.layers = self.seg_rg(x, self.nl, "layer")?; }
        if let Some(x) = segs.get(1) { s.outs = self.seg_rg(x, self.c, "out-channel")?; }
        if let Some(x) = segs.get(2) {
            if *x == "bias" {
                s.bias = true;
                if segs.len() > 3 { return Err("a bias has no taps: /layer/out/bias".into()); }
            } else {
                s.ins = self.seg_rg(x, self.c, "in-channel")?;
            }
        }
        if let Some(x) = segs.get(3) {
            let mut t: Vec<usize> = vec![];
            for part in x.split(',') {
                match tap_name(part) {
                    Some(v) => t.extend(v),
                    None => { let (lo, hi) = self.part_range(part, 9, "tap")?; t.extend(lo..=hi); }
                }
            }
            t.sort();
            t.dedup();
            s.taps = t;
        }
        Ok(s)
    }
}
