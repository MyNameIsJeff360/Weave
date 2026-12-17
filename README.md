# Weave

* **Research Paper:** [Weave: Intent-Level Weight Editing for Convolutional Networks, with In-Place Mult](./Weave%20Intent-Level%20Weight%20Editing%20for%20Convolutional%20Networks,%20with%20In-Place%20Mult.pdf)
* **Documentation:** [Weave Language Reference and User Guide](./Weave%20Language%20Reference%20and%20User%20Guide.pdf)

Weave is a small scripting language, built into a native model viewer, for editing the weights of a trained neural network by intent instead of by offsets.

How it works. You pick weights by address, either /layer/out/in/tap or tensor "*.mlp.down_proj.weight" by name. You pipe them through filters, actions and reads, for example /2..4/*/* -> small 0.02 -> zero. The selection is fixed when the pipe starts, and a script is all-or-nothing: if any statement fails, nothing changes. It has snapshots, undo, loops, functions and a since read that measures how far an edit moved the model.

Formats. It edits .bin, .safetensors and PyTorch .pt/.pth/.ckpt files with the same scripts. Saving patches only the bytes you changed, and loading never executes code from the file.

Receipts. An edit can be saved with a record of the script and the SHA-256 of the input and output. --verify replays it and checks the result byte for byte, and --diff shows what changed per tensor.

Measured on my machine (9070xt, 9950x3d, 32gb ddr5 on synthetic models up to 4.13M parameters):

Locality: at most 4 bytes of file change per edited value.
Atomicity and determinism: failing scripts left the input untouched, and seeded runs were byte-identical.
Accuracy: script statistics matched closed-form expectations to within 0.06%.
Speed: about 69 ms start-up, and about 10 to 13 ns per weight for built-in bulk edits.


# Building from Source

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
