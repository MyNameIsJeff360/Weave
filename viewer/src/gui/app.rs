//! The per-frame update loop: menus, panels, script buttons and file dialogs.

use eframe::egui::{self, Align2, Color32, FontId};
use crate::gui::highlight::highlight;
use crate::gui::state::{Act, App, View};
use crate::gui::views::{channels, detail, grid, hist, overview};
use crate::help::{EXAMPLE, HELP};
use crate::stats::stats;

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _f: &mut eframe::Frame) {
        // drag & drop
        let dropped = ctx.input(|i| i.raw.dropped_files.clone());
        for f in dropped {
            if let Some(p) = &f.path { self.load_path(p); }
            else if let Some(b) = &f.bytes { self.load_bytes(f.name.clone(), b); }
        }
        let mut open = false;

        egui::TopBottomPanel::top("top").show(ctx, |ui| {
            ui.horizontal_wrapped(|ui| {
                if ui.button("📂 Open…").clicked() { open = true; }
                ui.label("(or drag & drop a .bin / .safetensors / .pt / .pth / .ckpt — log.csv for the loss curve, .weave for a script)");
                ui.checkbox(&mut self.show_script, "🛠 Script editor");
                if let Some(m) = self.m.as_mut() {
                    ui.separator();
                    ui.label(format!("{}{}", m.name, m.step.map(|s| format!("  @ step {s}")).unwrap_or_default()));
                }
            });
            if let Some(m) = self.m.as_mut() {
                let st = &mut self.st;
                ui.horizontal_wrapped(|ui| {
                    let cur = m.cands[m.sel];
                    egui::ComboBox::from_label("layers×ch").selected_text(format!("{}×{}", cur.0, cur.1)).show_ui(ui, |ui| {
                        for k in 0..m.cands.len() {
                            let t = format!("{}×{}", m.cands[k].0, m.cands[k].1);
                            ui.selectable_value(&mut m.sel, k, t);
                        }
                    });
                    let (nl, c) = m.cands[m.sel];
                    m.nl = nl; m.c = c;
                    st.tensor = st.tensor.min(m.tensors.len() - 1);
                    egui::ComboBox::from_label("tensor").selected_text(m.tensors[st.tensor].name.clone()).show_ui(ui, |ui| {
                        for k in 0..m.tensors.len() { ui.selectable_value(&mut st.tensor, k, m.tensors[k].name.clone()); }
                    });
                    ui.label("dilations");
                    if ui.add(egui::TextEdit::singleline(&mut st.dil_txt).desired_width(110.0)).changed() {
                        st.dil = st.dil_txt.split(',').filter_map(|x| x.trim().parse().ok()).collect();
                    }
                    ui.add(egui::Slider::new(&mut st.gain, 0.25..=8.0).logarithmic(true).text("contrast"));
                    ui.add(egui::Slider::new(&mut st.px, 2.0..=14.0).text("zoom"));
                    ui.checkbox(&mut st.global, "shared scale across layers");
                });
                if let Some(l) = st.layer { if l >= m.nl { st.layer = None; } }
            }
            if let Some(e) = &self.err { ui.colored_label(Color32::LIGHT_RED, e); }
        });
        if open {
            if let Some(p) = rfd::FileDialog::new().add_filter("model / log / script", &["bin", "safetensors", "pt", "pth", "ckpt", "csv", "weave", "txt"]).pick_file() { self.load_path(&p); }
        }

        // ---- Weave editor
        let mut act: Option<Act> = None;
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::Enter)) { act = Some(Act::Run); }
        if self.show_script {
            egui::TopBottomPanel::bottom("script").resizable(true).min_height(180.0).default_height(320.0).show(ctx, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.strong("Weave");
                    if ui.button("▶ Run (Ctrl+Enter)").clicked() { act = Some(Act::Run); }
                    if ui.button("👁 Dry run").clicked() { act = Some(Act::Dry); }
                    let can_undo = self.m.as_ref().map_or(false, |m| !m.undo.is_empty());
                    if ui.add_enabled(can_undo, egui::Button::new("↶ Undo")).clicked() { act = Some(Act::Undo); }
                    if ui.button("⟲ Revert to loaded").clicked() { act = Some(Act::Revert); }
                    ui.separator();
                    if ui.button("⤵ insert selection from view").clicked() { act = Some(Act::Insert); }
                    if ui.button("example").clicked() { act = Some(Act::Example); }
                    if ui.button("Load…").clicked() { act = Some(Act::LoadScr); }
                    if ui.button("Save…").clicked() { act = Some(Act::SaveScr); }
                    if ui.button("? Reference").clicked() { self.show_help = !self.show_help; }
                    ui.separator();
                    if ui.button("💾 Save edited model…").clicked() { act = Some(Act::SaveBin); }
                });
                ui.separator();
                egui::SidePanel::right("weave_log").resizable(true).default_width(480.0).min_width(220.0).show_inside(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.strong("Output");
                        if ui.button("📋 Copy output").clicked() { ui.ctx().copy_text(self.slog.join("\n")); }
                        if ui.button("Clear").clicked() { self.slog.clear(); }
                        ui.weak("(text below is selectable: Ctrl+A, Ctrl+C)");
                    });
                    let text = self.slog.join("\n");
                    let col = if self.slog_err { Color32::LIGHT_RED } else { ui.visuals().text_color() };
                    let rows = ((ui.available_height() / ui.text_style_height(&egui::TextStyle::Monospace)) as usize).max(4);
                    egui::ScrollArea::vertical().id_source("weave_log_scroll").auto_shrink([false, false]).show(ui, |ui| {
                        ui.add(egui::TextEdit::multiline(&mut text.as_str())
                            .font(egui::TextStyle::Monospace)
                            .text_color(col)
                            .desired_width(f32::INFINITY)
                            .desired_rows(rows)
                            .frame(false));
                    });
                });
                egui::CentralPanel::default().show_inside(ui, |ui| {
                    let rows = ((ui.available_height() / ui.text_style_height(&egui::TextStyle::Monospace)) as usize).max(6);
                    let mut layouter = |ui: &egui::Ui, text: &str, wrap: f32| {
                        let mut job = highlight(text, egui::TextStyle::Monospace.resolve(ui.style()), ui.visuals().text_color());
                        job.wrap.max_width = wrap;
                        ui.fonts(|f| f.layout_job(job))
                    };
                    egui::ScrollArea::vertical().id_source("weave_editor_scroll").auto_shrink([false, false]).show(ui, |ui| {
                        ui.add(egui::TextEdit::multiline(&mut self.script)
                            .id(egui::Id::new("weave_editor"))
                            .code_editor()
                            .desired_width(f32::INFINITY)
                            .desired_rows(rows)
                            .lock_focus(true)
                            .layouter(&mut layouter));
                    });
                });
            });
        }
        if self.show_help {
            let mut open = true;
            egui::Window::new("Weave reference").open(&mut open).default_width(580.0).default_height(540.0).show(ctx, |ui| {
                if ui.button("📋 Copy reference").clicked() { ui.ctx().copy_text(HELP.to_string()); }
                egui::ScrollArea::vertical().id_source("weave_help_scroll").auto_shrink([false, false]).show(ui, |ui| {
                    ui.add(egui::Label::new(egui::RichText::new(HELP).monospace()));
                });
            });
            self.show_help = open;
        }
        match act {
            Some(Act::Run) => self.exec(true),
            Some(Act::Dry) => self.exec(false),
            Some(Act::Undo) => {
                if let Some(m) = self.m.as_mut() {
                    if let Some(snap) = m.undo.pop() { m.apply(snap); self.slog = vec!["undone".into()]; self.slog_err = false; }
                }
            }
            Some(Act::Revert) => {
                if let Some(m) = self.m.as_mut() {
                    m.push_undo();
                    let o = m.orig.clone();
                    m.apply(o);
                    self.slog = vec!["reverted to the loaded file (undo available)".into()];
                    self.slog_err = false;
                }
            }
            Some(Act::Insert) => {
                let l = self.st.layer.unwrap_or(0);
                let (o, i) = self.st.sel;
                if !self.script.ends_with('\n') && !self.script.is_empty() { self.script.push('\n'); }
                self.script += &format!("/{l}/{o}/{i} -> show\n");
            }
            Some(Act::Example) => self.script = EXAMPLE.to_string(),
            Some(Act::LoadScr) => {
                if let Some(p) = rfd::FileDialog::new().add_filter("Weave script", &["weave", "txt"]).pick_file() {
                    match std::fs::read_to_string(&p) { Ok(t) => self.script = t, Err(e) => { self.slog = vec![e.to_string()]; self.slog_err = true; } }
                }
            }
            Some(Act::SaveScr) => {
                if let Some(p) = rfd::FileDialog::new().set_file_name("edit.weave").save_file() {
                    if let Err(e) = std::fs::write(&p, &self.script) { self.slog = vec![e.to_string()]; self.slog_err = true; }
                }
            }
            Some(Act::SaveBin) => {
                if let Some(m) = self.m.as_ref() {
                    let fname = format!("edited.{}", m.save_ext());
                    if let Some(p) = rfd::FileDialog::new().set_file_name(fname.as_str()).add_filter("model", &[m.save_ext()]).save_file() {
                        match m.encode().and_then(|b| std::fs::write(&p, b).map_err(|e| e.to_string())) {
                            Ok(()) => { self.slog = vec![format!("saved {}", p.display())]; self.slog_err = false; }
                            Err(e) => { self.slog = vec![e.to_string()]; self.slog_err = true; }
                        }
                    }
                }
            }
            None => {}
        }

        if let Some(m) = self.m.as_ref() {
            egui::SidePanel::left("layers").resizable(false).default_width(150.0).show(ctx, |ui| {
                ui.heading("Network");
                let st = &mut self.st;
                ui.selectable_value(&mut st.layer, None, "Overview");
                ui.separator();
                for l in 0..m.nl {
                    let r = stats(m.layer(st.tensor, l)).rms;
                    let label = format!("L{l}  d={}  rms {r:.3}", st.dil(l));
                    ui.selectable_value(&mut st.layer, Some(l), label);
                }
            });
            if let Some(l) = self.st.layer {
                if matches!(self.st.view, View::Kernels | View::Norms) {
                    egui::SidePanel::right("detail").default_width(280.0).show(ctx, |ui| detail(ui, m, &mut self.st, l));
                }
            }
        }

        egui::CentralPanel::default().show(ctx, |ui| {
            let Some(m) = self.m.as_ref() else {
                ui.centered_and_justified(|ui| { ui.heading("Drag & drop a model (.bin, .safetensors, .pt, .ckpt) here"); });
                return;
            };
            let st = &mut self.st;
            match st.layer {
                None => overview(ui, m, st, &self.log),
                Some(l) => {
                    let s = stats(m.layer(st.tensor, l));
                    ui.horizontal(|ui| {
                        ui.selectable_value(&mut st.view, View::Kernels, "Kernels");
                        ui.selectable_value(&mut st.view, View::Norms, "Norm matrix");
                        ui.selectable_value(&mut st.view, View::Channels, "Channels");
                        ui.selectable_value(&mut st.view, View::Hist, "Histogram");
                    });
                    ui.label(format!(
                        "L{l} dil {} | min {:+.4}  max {:+.4}  mean {:+.4}  std {:.4}  rms {:.4}  ≈0: {:.1}%{}",
                        st.dil(l), s.min, s.max, s.mean, s.std, s.rms, s.small * 100.0,
                        if s.bad > 0 { format!("  ⚠ {} non-finite", s.bad) } else { String::new() }));
                    match st.view {
                        View::Kernels | View::Norms => {
                            ui.label("rows = output channel, columns = input channel. Red/blue = ± weight, shaded = never-trained connection. Click a cell for detail.");
                            grid(ui, m, st, l, st.view == View::Norms);
                        }
                        View::Channels => channels(ui, m, st, l),
                        View::Hist => hist(ui, m, st, l),
                    }
                }
            }
        });

        if ctx.input(|i| !i.raw.hovered_files.is_empty()) {
            let p = ctx.layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::new("drop")));
            let r = ctx.screen_rect();
            p.rect_filled(r, 0.0, Color32::from_black_alpha(170));
            p.text(r.center(), Align2::CENTER_CENTER, "Drop model to view", FontId::proportional(32.0), Color32::WHITE);
        }
    }
}
