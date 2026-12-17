//! Window state: which view is open, what is selected, and the app's own data.

use std::path::{Path, PathBuf};
use crate::help::EXAMPLE;
use crate::lang::interp::run_script;
use crate::model::{DEFAULT_DIL, Model, parse_model};

#[derive(PartialEq, Clone, Copy)]
pub(crate) enum View { Kernels, Norms, Channels, Hist }

pub(crate) struct ViewState {
    pub(crate) tensor: usize,
    pub(crate) layer: Option<usize>, // None = overview
    pub(crate) view: View,
    pub(crate) dil_txt: String,
    pub(crate) dil: Vec<u32>,
    pub(crate) gain: f32,
    pub(crate) global: bool,
    pub(crate) px: f32,
    pub(crate) sel: (usize, usize), // (out, in)
}

impl ViewState {
    pub(crate) fn dil(&self, l: usize) -> u32 { self.dil.get(l).copied().unwrap_or(1) }
}

pub(crate) struct App {
    pub(crate) m: Option<Model>,
    pub(crate) err: Option<String>,
    pub(crate) log: Vec<[f64; 2]>,
    pub(crate) st: ViewState,
    pub(crate) script: String,
    pub(crate) slog: Vec<String>,
    pub(crate) slog_err: bool,
    pub(crate) show_script: bool,
    pub(crate) show_help: bool,
}

impl App {
    pub(crate) fn new(path: Option<PathBuf>) -> Self {
        let mut a = App {
            m: None, err: None, log: vec![], script: EXAMPLE.to_string(), slog: vec![], slog_err: false, show_script: true, show_help: false,
            st: ViewState {
                tensor: 0, layer: None, view: View::Kernels,
                dil_txt: DEFAULT_DIL.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(","),
                dil: DEFAULT_DIL.to_vec(), gain: 1.0, global: false, px: 5.0, sel: (0, 0),
            },
        };
        if let Some(p) = path { a.load_path(&p); }
        a
    }

    pub(crate) fn exec(&mut self, apply: bool) {
        self.slog_err = true;
        match run_script(self.m.as_ref(), &self.script) {
            Err(e) => {
                let mut out: Vec<String> = e.lines().map(|l| l.to_string()).collect();
                let n = e.strip_prefix("line ").and_then(|r| r.split(':').next()).and_then(|x| x.trim().parse::<usize>().ok());
                if let Some(n) = n {
                    if let Some(src) = self.script.lines().nth(n.saturating_sub(1)) { out.push(format!("      > {}", src.trim())); }
                }
                self.slog = out;
            }
            // The script loaded a model itself via `import "path"`. There's nothing
            // of the old model (if any) left to diff against, so just adopt it.
            Ok((data, mut log, Some(mut new_m))) => {
                new_m.apply(data);
                log.push(format!(
                    "── {}",
                    if apply { "imported and loaded (view tensor 'Edits' to see any further edits)".to_string() }
                    else { "dry run: imported, but not loaded — press Run to actually load it".to_string() }
                ));
                if apply {
                    self.st.tensor = 0;
                    self.st.layer = None;
                    self.st.sel = (0, 0);
                    self.m = Some(new_m);
                    self.err = None;
                }
                self.slog = log;
                self.slog_err = false;
            }
            Ok((data, mut log, None)) => {
                let Some(m) = self.m.as_mut() else {
                    self.slog = vec!["load a model first, or start the script with  import \"path\\to\\model.bin\"".into()];
                    return;
                };
                let (mut ch, mut mx) = (0usize, 0f32);
                for k in 0..data[0].len() {
                    let d = (data[0][k] - m.tensors[0].data[k]).abs();
                    if d > 0.0 { ch += 1; mx = mx.max(d); }
                }
                log.push(format!("── {ch} raw weights changed (max |Δ| {mx:.5}) — {}", if apply { "APPLIED (view tensor 'Edits' to see the diff)" } else { "dry run, nothing applied" }));
                if apply { m.push_undo(); m.apply(data); }
                self.slog = log;
                self.slog_err = false;
            }
        }
    }

    pub(crate) fn load_path(&mut self, p: &Path) {
        match std::fs::read(p) {
            Ok(b) => self.load_bytes(p.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(), &b),
            Err(e) => self.err = Some(format!("{}: {e}", p.display())),
        }
    }

    pub(crate) fn load_bytes(&mut self, name: String, b: &[u8]) {
        let low = name.to_lowercase();
        if low.ends_with(".weave") || low.ends_with(".txt") {
            self.script = String::from_utf8_lossy(b).into_owned();
            self.show_script = true;
            return;
        }
        if name.to_lowercase().ends_with(".csv") {
            let txt = String::from_utf8_lossy(b);
            self.log = txt.lines().filter_map(|l| {
                let mut it = l.split(',');
                Some([it.next()?.trim().parse::<f64>().ok()?, it.next()?.trim().parse::<f64>().ok()?])
            }).collect();
            self.err = if self.log.is_empty() { Some("no step,loss rows found in csv".into()) } else { None };
            return;
        }
        match parse_model(name, b) {
            Ok(m) => {
                self.st.tensor = 0;
                self.st.layer = None;
                self.st.sel = (0, 0);
                if let Some(s) = &m.src {
                    let mut l: Vec<String> = vec![];
                    if m.pad > 0 {
                        l.push(format!("note: these tensors aren't a stack of 3x3 conv layers, so they're shown as a flat {}x{} grid padded with {} zeros (padding is dropped on save)", m.nl, m.c, m.pad));
                    }
                    l.extend(s.describe().lines().map(|x| x.to_string()));
                    self.slog = l;
                    self.slog_err = false;
                }
                self.m = Some(m);
                self.err = None;
            }
            Err(e) => self.err = Some(e),
        }
    }
}

pub(crate) enum Act { Run, Dry, Undo, Revert, Insert, Example, LoadScr, SaveScr, SaveBin }
