//! Colour ramps used by the weight views.

use eframe::egui::Color32;

pub(crate) fn mix(a: [f32; 3], b: [f32; 3], t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    Color32::from_rgb((a[0] + (b[0] - a[0]) * t) as u8, (a[1] + (b[1] - a[1]) * t) as u8, (a[2] + (b[2] - a[2]) * t) as u8)
}

pub(crate) fn div(v: f32, s: f32) -> Color32 {
    if !v.is_finite() { return Color32::from_rgb(255, 0, 255); }
    let t = (v / s).clamp(-1.0, 1.0);
    let w = [242.0, 242.0, 242.0];
    if t >= 0.0 { mix(w, [210.0, 45.0, 35.0], t) } else { mix(w, [35.0, 85.0, 215.0], -t) }
}

pub(crate) fn seq(v: f32, s: f32) -> Color32 {
    let t = if v.is_finite() { (v / s).clamp(0.0, 1.0) } else { 0.0 };
    if t < 0.5 { mix([15.0, 15.0, 40.0], [180.0, 50.0, 120.0], t * 2.0) } else { mix([180.0, 50.0, 120.0], [250.0, 225.0, 70.0], t * 2.0 - 1.0) }
}
