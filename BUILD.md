# Weave toolkit - build guide

    weave-toolkit/
      viewer/            Rust model viewer (src/main.rs + src/formats.rs)
      vscode-extension/  VS Code extension (run build.bat here)
      test-models/       small .safetensors / .pt / .ckpt files + generator script

## 1. Build the viewer
`viewer/` is a complete cargo project: `Cargo.toml` plus a `src/` folder split by job
(see `viewer/CODEMAP.md`). From inside `viewer/`:

    cargo build --release

The executable is `target\release\modelviewer.exe` (the crate name is `modelviewer`).
The `Cargo.toml` was reconstructed from the source's imports (eframe/egui 0.29, egui_plot 0.29,
rfd 0.15) because the original wasn't available. If you already have your own working
`Cargo.toml`, keep yours and replace your project's `src/` folder with this one.
Needs Rust 1.76 or newer (https://rustup.rs) and an internet connection the first time, to fetch crates.

## 2. Build the VS Code extension
Open `vscode-extension/` and double-click `build.bat`. It needs Node.js, packages
`weave-language-0.4.0.vsix` and installs it if the `code` command is on PATH.

## 3. Point VS Code at the viewer
Settings -> search "Weave" -> set `weave.viewerPath` to
`...\target\release\<your-crate-name>.exe`.

## 4. Try it
    <viewer>.exe --info test-models\test_conv.pt
Open a .weave file and press Ctrl+Enter; start the script with e.g.
`import "C:/path/to/test-models/test_conv.safetensors"`.

## 5. Receipts (reproducible edits)
    <viewer>.exe --run vscode-extension\receipt_demo.weave --apply --out edited.safetensors --receipt edited.receipt.json
    <viewer>.exe --verify edited.receipt.json
    <viewer>.exe --diff test-models\test_conv.safetensors edited.safetensors
In VS Code: "Weave: Run, Apply and Save Receipt" and "Weave: Verify Receipt...".
