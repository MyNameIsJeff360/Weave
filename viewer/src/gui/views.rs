//! The painted views: kernel grid, detail panel, channel bars, histogram, architecture and overview.

use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Sense, Stroke, Vec2};
use egui_plot::{Bar, BarChart, Line, Plot, PlotPoints};
use crate::gui::colors::{div, mix, seq};
use crate::gui::state::ViewState;
use crate::model::{Model, RGB_OUT, live_input};
use crate::stats::{abs_max, knorm, stats};

pub(crate) fn scale_for(m: &Model, s: &ViewState, l: usize) -> f32 {
    let nw = m.nw();
    let base = if s.global {
        (0..m.nl).map(|k| abs_max(&m.layer(s.tensor, k)[..nw])).fold(0.0, f32::max)
    } else {
        abs_max(&m.layer(s.tensor, l)[..nw])
    };
    (base / s.gain).max(1e-12)
}

pub(crate) fn is_dead(m: &Model, l: usize, o: usize, i: usize) -> bool {
    (l == 0 && !live_input(i)) || (l + 1 == m.nl && o >= RGB_OUT)
}

pub(crate) fn kernel_text(d: &[f32], c: usize, o: usize, i: usize) -> String {
    let b = (o * c + i) * 9;
    let mut s = String::new();
    for ky in 0..3 {
        for kx in 0..3 { s += &format!("{:+.4}  ", d[b + ky * 3 + kx]); }
        s.push('\n');
    }
    s
}

pub(crate) fn grid(ui: &mut egui::Ui, m: &Model, s: &mut ViewState, l: usize, norm_mode: bool) {
    let c = m.c;
    let d = m.layer(s.tensor, l);
    let scale = scale_for(m, s, l);
    let nscale = if norm_mode {
        let mut mx = 0.0f32;
        for o in 0..c { for i in 0..c { mx = mx.max(knorm(d, c, o, i)); } }
        (mx / s.gain).max(1e-12)
    } else { 1.0 };
    let px = s.px;
    let cell = if norm_mode { px * 3.0 } else { px * 3.0 + 2.0 };
    let lab = 26.0;
    egui::ScrollArea::both().show(ui, |ui| {
        let (resp, p) = ui.allocate_painter(Vec2::splat(lab + cell * c as f32), Sense::click());
        let origin = resp.rect.min + Vec2::splat(lab);
        let clip = ui.clip_rect();
        let rng = |lo: f32, hi: f32, o: f32| -> (usize, usize) {
            (((lo - o) / cell).floor().max(0.0) as usize, (((hi - o) / cell).ceil().max(0.0) as usize).min(c))
        };
        let (o_lo, o_hi) = rng(clip.min.y, clip.max.y, origin.y);
        let (i_lo, i_hi) = rng(clip.min.x, clip.max.x, origin.x);
        let tc = ui.visuals().text_color();
        let step = if cell < 12.0 { 4 } else if cell < 20.0 { 2 } else { 1 };
        for k in (0..c).step_by(step) {
            p.text(Pos2::new(origin.x + (k as f32 + 0.5) * cell, resp.rect.min.y + lab * 0.5), Align2::CENTER_CENTER, k.to_string(), FontId::monospace(10.0), tc);
            p.text(Pos2::new(resp.rect.min.x + lab * 0.5, origin.y + (k as f32 + 0.5) * cell), Align2::CENTER_CENTER, k.to_string(), FontId::monospace(10.0), tc);
        }
        for o in o_lo..o_hi {
            for i in i_lo..i_hi {
                let x0 = origin.x + i as f32 * cell;
                let y0 = origin.y + o as f32 * cell;
                if norm_mode {
                    p.rect_filled(Rect::from_min_size(Pos2::new(x0, y0), Vec2::splat(cell)), 0.0, seq(knorm(d, c, o, i), nscale));
                } else {
                    let b = (o * c + i) * 9;
                    for k in 0..9 {
                        let r = Rect::from_min_size(Pos2::new(x0 + (k % 3) as f32 * px, y0 + (k / 3) as f32 * px), Vec2::splat(px));
                        p.rect_filled(r, 0.0, div(d[b + k], scale));
                    }
                }
                if is_dead(m, l, o, i) {
                    p.rect_filled(Rect::from_min_size(Pos2::new(x0, y0), Vec2::splat(cell)), 0.0, Color32::from_black_alpha(150));
                }
            }
        }
        let hov = resp.hover_pos().and_then(|pos| {
            let q = pos - origin;
            if q.x < 0.0 || q.y < 0.0 { return None; }
            let (i, o) = ((q.x / cell) as usize, (q.y / cell) as usize);
            (i < c && o < c).then_some((o, i))
        });
        let (so, si) = s.sel;
        if so < c && si < c {
            p.rect_stroke(Rect::from_min_size(Pos2::new(origin.x + si as f32 * cell, origin.y + so as f32 * cell), Vec2::splat(cell)), 0.0, Stroke::new(2.0_f32, Color32::YELLOW));
        }
        if let Some((o, i)) = hov {
            if resp.clicked() { s.sel = (o, i); }
            let dead = is_dead(m, l, o, i);
            resp.on_hover_ui_at_pointer(|ui| {
                ui.label(format!("layer {l}: out {o} ← in {i}   |k|₂ = {:.4}", knorm(d, c, o, i)));
                ui.monospace(kernel_text(d, c, o, i));
                if dead { ui.weak("never trained (input channel unused / output channel not in loss)"); }
            });
        }
    });
}

pub(crate) fn detail(ui: &mut egui::Ui, m: &Model, s: &mut ViewState, l: usize) {
    let c = m.c;
    let d = m.layer(s.tensor, l);
    let (mut o, mut i) = s.sel;
    if o >= c || i >= c { o = 0; i = 0; s.sel = (0, 0); }
    ui.heading(format!("out {o} ← in {i}"));
    ui.horizontal(|ui| {
        ui.label("out");
        if ui.add(egui::DragValue::new(&mut s.sel.0).range(0..=c - 1)).changed() {}
        ui.label("in");
        ui.add(egui::DragValue::new(&mut s.sel.1).range(0..=c - 1));
    });
    let (o, i) = s.sel;
    let b = (o * c + i) * 9;
    let km = abs_max(&d[b..b + 9]).max(1e-12);
    egui::Grid::new("kd").spacing([4.0, 4.0]).show(ui, |ui| {
        for ky in 0..3 {
            for kx in 0..3 {
                let v = d[b + ky * 3 + kx];
                let (r, _) = ui.allocate_exact_size(Vec2::new(66.0, 46.0), Sense::hover());
                ui.painter().rect_filled(r, 3.0, div(v, km));
                let t = (v / km).abs();
                ui.painter().text(r.center(), Align2::CENTER_CENTER, format!("{v:+.4}"), FontId::monospace(12.0), if t > 0.6 { Color32::WHITE } else { Color32::BLACK });
            }
            ui.end_row();
        }
    });
    ui.label(format!("taps sample pixels {} px apart (dilation)", s.dil(l)));
    ui.label(format!("|k|₂ = {:.4}   bias[out {o}] = {:+.4}", knorm(d, c, o, i), d[m.nw() + o]));
    if is_dead(m, l, o, i) { ui.colored_label(Color32::LIGHT_RED, "this connection is never trained"); }
    ui.separator();
    ui.strong(format!("strongest inputs into out {o}"));
    let mut v: Vec<(usize, f32)> = (0..c).map(|k| (k, knorm(d, c, o, k))).collect();
    v.sort_by(|a, b| b.1.total_cmp(&a.1));
    for (k, n) in v.iter().take(6) {
        if ui.selectable_label(*k == i, format!("in {k:>3}   {n:.4}")).clicked() { s.sel.1 = *k; }
    }
    ui.separator();
    ui.strong(format!("strongest consumers of in {i}"));
    let mut v: Vec<(usize, f32)> = (0..c).map(|k| (k, knorm(d, c, k, i))).collect();
    v.sort_by(|a, b| b.1.total_cmp(&a.1));
    for (k, n) in v.iter().take(6) {
        if ui.selectable_label(*k == o, format!("out {k:>3}   {n:.4}")).clicked() { s.sel.0 = *k; }
    }
}

pub(crate) fn channels(ui: &mut egui::Ui, m: &Model, s: &ViewState, l: usize) {
    let c = m.c;
    let nw = m.nw();
    let d = m.layer(s.tensor, l);
    let inn: Vec<f32> = (0..c).map(|o| (0..c).map(|i| knorm(d, c, o, i).powi(2)).sum::<f32>().sqrt()).collect();
    let out: Vec<f32> = if l + 1 < m.nl {
        let nx = m.layer(s.tensor, l + 1);
        (0..c).map(|i| (0..c).map(|o| knorm(nx, c, o, i).powi(2)).sum::<f32>().sqrt()).collect()
    } else { vec![f32::NAN; c] };
    let mi = inn.iter().cloned().fold(1e-12, f32::max);
    let mo = out.iter().cloned().filter(|x| x.is_finite()).fold(1e-12, f32::max);
    ui.label("incoming = weight norm feeding this channel; used by next layer = weight norm reading it. Both ≈ 0 means a dead channel (relu always off / ignored).");
    egui::ScrollArea::vertical().show(ui, |ui| {
        egui::Grid::new("ch").striped(true).spacing([14.0, 4.0]).show(ui, |ui| {
            for h in ["ch", "bias", "incoming", "used by next layer", ""] { ui.strong(h); }
            ui.end_row();
            for o in 0..c {
                ui.monospace(format!("{o:>3}"));
                ui.monospace(format!("{:+.4}", d[nw + o]));
                ui.add(egui::ProgressBar::new(inn[o] / mi).desired_width(150.0).text(format!("{:.3}", inn[o])));
                if out[o].is_finite() {
                    ui.add(egui::ProgressBar::new(out[o] / mo).desired_width(150.0).text(format!("{:.3}", out[o])));
                } else if o < RGB_OUT {
                    ui.label(["R", "G", "B"][o].to_string() + " correction output");
                } else { ui.weak("unused output"); }
                let weak_in = inn[o] < 0.1 * mi;
                let weak_out = out[o].is_finite() && out[o] < 0.1 * mo;
                if weak_in && weak_out { ui.colored_label(Color32::LIGHT_RED, "likely dead"); }
                else if weak_in { ui.colored_label(Color32::YELLOW, "weak input"); }
                else if weak_out { ui.colored_label(Color32::YELLOW, "ignored downstream"); }
                else { ui.label(""); }
                ui.end_row();
            }
        });
    });
}

pub(crate) fn hist(ui: &mut egui::Ui, m: &Model, s: &ViewState, l: usize) {
    let w = &m.layer(s.tensor, l)[..m.nw()];
    let am = abs_max(w).max(1e-12);
    let nb = 64usize;
    let bw = 2.0 * am / nb as f32;
    let mut cnt = vec![0u32; nb];
    for &x in w.iter().filter(|x| x.is_finite()) {
        cnt[(((x + am) / bw) as usize).min(nb - 1)] += 1;
    }
    let bars: Vec<Bar> = cnt.iter().enumerate().map(|(k, &n)| Bar::new((-am + (k as f32 + 0.5) * bw) as f64, n as f64).width(bw as f64 * 0.95)).collect();
    ui.label(format!("weight histogram (layer {l}, {} weights, biases excluded)", w.len()));
    Plot::new("hist").height(300.0).show(ui, |p| p.bar_chart(BarChart::new(bars)));
}

pub(crate) fn arch(ui: &mut egui::Ui, m: &Model, s: &mut ViewState) {
    let (bw, bh, gap) = (118.0, 70.0, 30.0);
    let rms: Vec<f32> = (0..m.nl).map(|l| stats(m.layer(s.tensor, l)).rms).collect();
    let mr = rms.iter().cloned().fold(1e-12, f32::max);
    egui::ScrollArea::horizontal().show(ui, |ui| {
        let w = (bw + gap) * (m.nl as f32 + 2.0);
        let (resp, p) = ui.allocate_painter(Vec2::new(w, bh + 10.0), Sense::click());
        let tc = ui.visuals().text_color();
        let rect_of = |k: usize| Rect::from_min_size(resp.rect.min + Vec2::new(k as f32 * (bw + gap), 5.0), Vec2::new(bw, bh));
        let draw = |k: usize, txt: String, col: Color32, sel: bool| {
            let r = rect_of(k);
            p.rect_filled(r, 6.0, col);
            if sel { p.rect_stroke(r, 6.0, Stroke::new(2.5_f32, Color32::YELLOW)); }
            p.text(r.center(), Align2::CENTER_CENTER, txt, FontId::proportional(13.0), Color32::WHITE);
            if k > 0 {
                let (a, b) = (rect_of(k - 1).right_center(), r.left_center());
                p.line_segment([a, b], Stroke::new(1.5_f32, tc));
            }
        };
        let g = Color32::from_gray(70);
        draw(0, "input\n16 features\n+ baseline rgb".into(), g, false);
        for l in 0..m.nl {
            draw(l + 1, format!("L{l}  conv3×3\ndilation {}\n{}→{}  rms {:.3}", s.dil(l), m.c, m.c, rms[l]),
                 mix([40.0, 60.0, 110.0], [200.0, 110.0, 30.0], rms[l] / mr), s.layer == Some(l));
        }
        draw(m.nl + 1, "output\nrgb residual\n(ch 0..2)".into(), g, false);
        if resp.clicked() {
            if let Some(pos) = resp.interact_pointer_pos() {
                for l in 0..m.nl { if rect_of(l + 1).contains(pos) { s.layer = Some(l); } }
            }
        }
    });
}

pub(crate) fn overview(ui: &mut egui::Ui, m: &Model, s: &mut ViewState, log: &[[f64; 2]]) {
    egui::ScrollArea::vertical().show(ui, |ui| {
        let rf = 1 + 2 * (0..m.nl).map(|l| s.dil(l) as usize).sum::<usize>();
        ui.heading(&m.name);
        ui.label(format!(
            "{} layers × {} channels | {} parameters/tensor | file {:.1} KB{} | receptive field {rf}×{rf} px (from dilations {})",
            m.nl, m.c, m.n, m.file_len as f64 / 1024.0,
            m.step.map(|x| format!(" | trained {x} steps")).unwrap_or_default(), s.dil_txt));
        ui.add_space(6.0);
        arch(ui, m, s);
        ui.add_space(8.0);
        ui.strong(format!("per-layer statistics — {}", m.tensors[s.tensor].name));
        egui::Grid::new("ov").striped(true).spacing([14.0, 4.0]).show(ui, |ui| {
            for h in ["layer", "dil", "params", "min", "max", "mean", "std", "rms", "‖·‖₂", "≈0 %", "non-finite"] { ui.strong(h); }
            ui.end_row();
            for l in 0..m.nl {
                let st = stats(m.layer(s.tensor, l));
                if ui.selectable_label(false, format!("L{l}")).clicked() { s.layer = Some(l); }
                ui.monospace(s.dil(l).to_string());
                ui.monospace(m.sz().to_string());
                ui.monospace(format!("{:+.4}", st.min));
                ui.monospace(format!("{:+.4}", st.max));
                ui.monospace(format!("{:+.4}", st.mean));
                ui.monospace(format!("{:.4}", st.std));
                ui.monospace(format!("{:.4}", st.rms));
                ui.monospace(format!("{:.3}", st.l2));
                ui.monospace(format!("{:.1}", st.small * 100.0));
                if st.bad > 0 { ui.colored_label(Color32::LIGHT_RED, st.bad.to_string()); } else { ui.monospace("0"); }
                ui.end_row();
            }
        });
        ui.add_space(8.0);
        let bars: Vec<Bar> = (0..m.nl).map(|l| Bar::new(l as f64, stats(m.layer(s.tensor, l)).rms as f64).width(0.7)).collect();
        ui.strong("rms per layer");
        Plot::new("rms").height(160.0).show(ui, |p| p.bar_chart(BarChart::new(bars)));
        if !log.is_empty() {
            ui.add_space(8.0);
            ui.strong("training loss (log.csv)");
            let pts: Vec<[f64; 2]> = log.to_vec();
            Plot::new("loss").height(200.0).show(ui, |p| p.line(Line::new(PlotPoints::from(pts)).name("loss")));
        }
    });
}
