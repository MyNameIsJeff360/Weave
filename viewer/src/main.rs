//! Viewer for the checkpoint format written by the ray-reconstruction trainer
//! (`model/latest.bin`, `model/ckpt_*.bin`).
//!
//! File layout (little endian):
//!   u32 magic 0x52524E35 | u32 step | u32 n | f32[n] weights | f32[n] adam_m | f32[n] adam_v | f32[n] ema
//! where n = NL * (C*C*9 + C); per layer: weights[(o*C + i)*9 + k] (k = ky*3+kx), then C biases.
//!
//! Files without that header are treated as one raw f32 array.
//! Drop a `log.csv` (step,loss,lr,sps) on the window to plot the training loss too.
//!
//! Other containers are detected by content and edited in place (see formats.rs):
//! `.safetensors`, and PyTorch `.pt` / `.pth` / `.ckpt` (incl. Lightning checkpoints).
//! Edits are patched back into the original file, so untouched data stays bit-identical.

mod cli;
mod formats;
mod gui;
mod help;
mod lang;
mod model;
mod receipt;
mod stats;

use eframe::egui;
use std::path::PathBuf;
use crate::cli::{run_diff, run_headless, run_info, run_verify};
use crate::gui::state::App;

fn main() -> eframe::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    // `modelviewer --run script.weave [--model file.bin] [--apply] [--out file.bin]`
    // runs a Weave script with no window at all — this is what lets an editor's
    // "Run" button (e.g. the Weave VS Code extension) execute a .weave file.
    if args.first().map(String::as_str) == Some("--run") {
        run_headless(&args[1..]);
        return Ok(());
    }
    // `modelviewer --info file.safetensors|.pt|.ckpt|.bin` lists what the file contains.
    if args.first().map(String::as_str) == Some("--info") {
        run_info(&args[1..]);
        return Ok(());
    }
    if args.first().map(String::as_str) == Some("--verify") {
        run_verify(&args[1..]);
        return Ok(());
    }
    if args.first().map(String::as_str) == Some("--diff") {
        run_diff(&args[1..]);
        return Ok(());
    }
    let path = args.first().map(PathBuf::from);
    let o = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1280.0, 800.0]).with_drag_and_drop(true),
        ..Default::default()
    };
    eframe::run_native("NN model viewer", o, Box::new(move |_| Ok(Box::new(App::new(path.clone())))))
}
