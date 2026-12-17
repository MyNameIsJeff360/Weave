//! Reads: statistics computed from a selection without changing it.

use crate::lang::interp::Interp;
use crate::lang::select::{Sel, validate};
use crate::lang::value::Val;
use crate::stats::stats;

impl Interp {
    pub(crate) fn read_stat(&self, v: &str, sel: &Sel, snap: Option<&str>, q: f64) -> Result<Val, String> {
        validate(sel)?;
        let mask = self.mask(sel);
        let vals: Vec<f32> = mask.iter().map(|&x| self.data[self.rt][x]).collect();
        if v == "vals" { return Ok(Val::List(vals.iter().map(|&x| Val::Num(x as f64)).collect())); }
        if v == "since" {
            let name = snap.ok_or_else(|| "since needs a snapshot name".to_string())?;
            let sd = self.snaps.get(name).ok_or_else(|| format!("no snapshot called '{name}' (make one with  snapshot \"{name}\")"))?;
            let mut ss = 0f64;
            for &x in &mask { let d = (self.data[self.rt][x] - sd[self.rt][x]) as f64; ss += d * d; }
            return Ok(Val::Num((ss / mask.len().max(1) as f64).sqrt()));
        }
        let s = stats(&vals);
        Ok(Val::Num(match v {
            "count" => vals.len() as f64,
            "mean" => s.mean as f64,
            "std" => s.std as f64,
            "rms" => s.rms as f64,
            "min" => s.min as f64,
            "max" => s.max as f64,
            "norm" => s.l2 as f64,
            "absmean" => vals.iter().map(|x| x.abs() as f64).sum::<f64>() / vals.len().max(1) as f64,
            "median" => {
                let mut t = vals.clone();
                t.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                if t.is_empty() { 0.0 } else { t[t.len() / 2] as f64 }
            }
            "amax" => vals.iter().fold(0f32, |a, &b| a.max(b.abs())) as f64,
            "sparsity" => if vals.is_empty() { 0.0 } else { vals.iter().filter(|x| x.abs() < 1e-4).count() as f64 / vals.len() as f64 },
            "quantile" => {
                let mut t: Vec<f32> = vals.iter().map(|x| x.abs()).collect();
                t.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                if t.is_empty() { 0.0 } else { t[(((t.len() - 1) as f64) * q).round() as usize] as f64 }
            }
            "l1" => vals.iter().map(|x| x.abs() as f64).sum::<f64>(),
            _ => vals.iter().map(|&x| x as f64).sum::<f64>(),
        }))
    }
}
