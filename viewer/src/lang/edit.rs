//! The arithmetic behind actions: applying an operation to selected values, kernels and channel permutations.

use crate::lang::select::Action;

pub(crate) fn preset(n: &str) -> Option<[f32; 9]> {
    Some(match n {
        "identity" => [0., 0., 0., 0., 1., 0., 0., 0., 0.],
        "box" => [1. / 9.; 9],
        "gauss" => [1. / 16., 2. / 16., 1. / 16., 2. / 16., 4. / 16., 2. / 16., 1. / 16., 2. / 16., 1. / 16.],
        "sobelx" => [-1., 0., 1., -2., 0., 2., -1., 0., 1.],
        "sobely" => [-1., -2., -1., 0., 0., 0., 1., 2., 1.],
        "laplacian" => [0., 1., 0., 1., -4., 1., 0., 1., 0.],
        "sharpen" => [0., -1., 0., -1., 5., -1., 0., -1., 0.],
        "edge" => [-1., -1., -1., -1., 8., -1., -1., -1., -1.],
        _ => return None,
    })
}

pub(crate) fn h32(x: u32) -> u32 {
    let s = x.wrapping_mul(747796405).wrapping_add(2891336453);
    let w = ((s >> ((s >> 28) + 4)) ^ s).wrapping_mul(277803737);
    (w >> 22) ^ w
}

pub(crate) fn gauss(x: u32) -> f32 {
    let mut s = 0.0f32;
    for k in 0..4u32 { s += (h32(x.wrapping_add(k.wrapping_mul(0x9E3779B9))) >> 8) as f32 / 16777216.0; }
    (s - 2.0) * 1.732
}

pub(crate) fn apply_elem(d: &mut [f32], mask: &[usize], op: &Action, seed: u32) -> usize {
    let mut cnt = 0;
    for &x in mask {
        let old = d[x];
        let nv = match op {
            Action::Set(v) => *v,
            Action::Scale(v) => old * v,
            Action::Add(v) => old + v,
            Action::Clamp(a, b) => old.clamp(*a, *b),
            Action::Zero => 0.0,
            Action::Quantize(s) => if *s > 0.0 { (old / s).round() * s } else { old },
            Action::Random(s) => s * gauss(seed.wrapping_mul(2654435761) ^ (x as u32).wrapping_mul(40503)),
            Action::Noise(s) => old + s * gauss(seed.wrapping_mul(2654435761) ^ (x as u32).wrapping_mul(40503)),
            _ => old,
        };
        if nv != old { cnt += 1; }
        d[x] = nv;
    }
    cnt
}

pub(crate) fn apply_kern(d: &mut [f32], kb: &[usize], op: &Action) -> usize {
    let mut cnt = 0;
    for &b in kb {
        let mut old = [0f32; 9];
        old.copy_from_slice(&d[b..b + 9]);
        let mut new = old;
        match op {
            Action::Kernel(p) => new = *p,
            Action::Normalize(target) => {
                let n = old.iter().map(|x| x * x).sum::<f32>().sqrt();
                if n > 1e-12 { for j in 0..9 { new[j] = old[j] * target / n; } }
            }
            Action::Flip(horizontal) => {
                for ky in 0..3 {
                    for kx in 0..3 {
                        let (sx, sy) = if *horizontal { (2 - kx, ky) } else { (kx, 2 - ky) };
                        new[ky * 3 + kx] = old[sy * 3 + sx];
                    }
                }
            }
            Action::TopK(n) => {
                let mut ord: Vec<usize> = (0..9).collect();
                ord.sort_by(|&a, &b2| old[b2].abs().partial_cmp(&old[a].abs()).unwrap_or(std::cmp::Ordering::Equal));
                for &j in ord.iter().skip(*n) { new[j] = 0.0; }
            }
            Action::Smooth(t) => {
                let m = old.iter().sum::<f32>() / 9.0;
                for j in 0..9 { new[j] = old[j] * (1.0 - t) + m * t; }
            }
            Action::Rot(q) => {
                for _ in 0..(*q % 4) {
                    let cur = new;
                    for y in 0..3 { for x in 0..3 { new[y * 3 + x] = cur[(2 - x) * 3 + y]; } }
                }
            }
            Action::Transpose => { for y in 0..3 { for x in 0..3 { new[y * 3 + x] = old[x * 3 + y]; } } }
            _ => {}
        }
        for j in 0..9 { if new[j] != old[j] { cnt += 1; } d[b + j] = new[j]; }
    }
    cnt
}

pub(crate) fn apply_perm(d: &mut [f32], c: usize, sz: usize, l: usize, perm: &[usize]) {
    let nw = 9 * c * c;
    let base = l * sz;
    let old_w: Vec<f32> = d[base..base + nw].to_vec();
    let old_b: Vec<f32> = d[base + nw..base + nw + c].to_vec();
    for k in 0..c {
        let p = perm[k];
        d[base + k * c * 9..base + (k + 1) * c * 9].copy_from_slice(&old_w[p * c * 9..(p + 1) * c * 9]);
        d[base + nw + k] = old_b[p];
    }
    let n = (l + 1) * sz;
    let old_n: Vec<f32> = d[n..n + nw].to_vec();
    for o in 0..c { for k in 0..c { let p = perm[k]; for q in 0..9 { d[n + (o * c + k) * 9 + q] = old_n[(o * c + p) * 9 + q]; } } }
}

pub(crate) fn swap_ch(d: &mut [f32], c: usize, sz: usize, l: usize, a: usize, b: usize) {
    let nw = 9 * c * c;
    for i in 0..c { for k in 0..9 { d.swap(l * sz + (a * c + i) * 9 + k, l * sz + (b * c + i) * 9 + k); } }
    d.swap(l * sz + nw + a, l * sz + nw + b);
    for o in 0..c { for k in 0..9 { d.swap((l + 1) * sz + (o * c + a) * 9 + k, (l + 1) * sz + (o * c + b) * 9 + k); } }
}
