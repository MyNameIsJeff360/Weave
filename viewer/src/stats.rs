//! Small numeric helpers: summary statistics of a slice and kernel norms.

#[derive(Default, Clone, Copy)]
pub(crate) struct Stats { pub(crate) min: f32, pub(crate) max: f32, pub(crate) mean: f32, pub(crate) std: f32, pub(crate) rms: f32, pub(crate) l2: f32, pub(crate) small: f32, pub(crate) bad: usize }

pub(crate) fn stats(d: &[f32]) -> Stats {
    let mut s = Stats { min: f32::INFINITY, max: f32::NEG_INFINITY, ..Default::default() };
    let (mut n, mut sum, mut sq, mut small) = (0f64, 0f64, 0f64, 0usize);
    for &x in d {
        if !x.is_finite() { s.bad += 1; continue; }
        n += 1.0; sum += x as f64; sq += (x as f64) * (x as f64);
        s.min = s.min.min(x); s.max = s.max.max(x);
        if x.abs() < 1e-4 { small += 1; }
    }
    if n > 0.0 {
        let mean = sum / n;
        s.mean = mean as f32;
        s.rms = (sq / n).sqrt() as f32;
        s.std = (sq / n - mean * mean).max(0.0).sqrt() as f32;
        s.l2 = sq.sqrt() as f32;
        s.small = small as f32 / n as f32;
    } else { s.min = 0.0; s.max = 0.0; }
    s
}

pub(crate) fn abs_max(d: &[f32]) -> f32 { d.iter().filter(|x| x.is_finite()).fold(0.0f32, |a, &b| a.max(b.abs())) }

pub(crate) fn knorm(d: &[f32], c: usize, o: usize, i: usize) -> f32 {
    let b = (o * c + i) * 9;
    d[b..b + 9].iter().map(|x| x * x).sum::<f32>().sqrt()
}
