# Weave Language (VS Code extension)

Adds `.weave` support to VS Code for **Weave**, the weight-editing scripting
language built into the NN model viewer (`main.rs`):

- Syntax highlighting (keywords, `/path/` addresses, `$variables`, built-in
  verbs/functions, `-- comments`, `"strings with {interpolation}"`)
- A real **Run** command — a ▶ button in the editor title bar, `Ctrl+Enter`,
  and `Weave: Run Script` in the Command Palette — that actually executes the
  open script and streams its output into a "Weave" Output panel

Running a script requires the viewer to be compiled with the headless `--run`
mode added for this purpose (see below) — the GUI app alone can't be invoked
by an editor's Run button.

## 1. Build the model viewer

From the folder containing `main.rs`, `formats.rs` (new — keep them side by side) and
its `Cargo.toml`. No new crates are needed:

```
cargo build --release
```

This produces an executable (e.g. `target/release/modelviewer.exe` on
Windows, or `target/release/modelviewer` on macOS/Linux — the name matches
whatever your `Cargo.toml` `[package] name` is).

## 2. Build and install the extension

Run `build.bat` (Windows) from inside this folder. It will:

1. Check for Node.js / npm.
2. Use `npx @vscode/vsce package` to produce `weave-language-0.4.0.vsix`.
3. Install it into VS Code automatically with `code --install-extension` if
   the `code` CLI is on your PATH, otherwise it tells you how to install the
   `.vsix` by hand (Extensions panel → `...` → **Install from VSIX...**).

## 3. Point the extension at your executable

Open VS Code Settings (`Ctrl+,`) and search for **Weave**:

- **weave.viewerPath** — the full path to the executable from step 1, e.g.
  `C:\path\to\target\release\modelviewer.exe`. Required.
- **weave.modelPath** — optional. A default `.bin` checkpoint to load if your
  script doesn't start with its own `import "..."` statement.
- **weave.apply** — optional. If on, plain **Run** also saves the edited
  model back to disk (equivalent to passing `--apply`). There's also a
  separate **Weave: Run Script and Apply** command/button that always saves,
  regardless of this setting.

## Using it

Open any `.weave` file and either:

- Click the ▶ **Run** icon in the top-right of the editor tab, or
- Press **Ctrl+Enter** with the editor focused, or
- Run **Weave: Run Script** from the Command Palette (`Ctrl+Shift+P`).

Output (the same log you'd see in the viewer's own script panel) appears in
the **Weave** Output channel (View → Output, then pick "Weave" from the
dropdown — it also opens automatically on Run).

Since a script can now load its own model with `import "path\to\model.bin"`
(see the viewer's built-in Weave reference, or the `## 1.` note at the top of
it), you often don't need `weave.modelPath` at all — just start the script
with `import`:

```
import "C:/models/latest.bin"
/*/*/* -> prune 0.3
```

## Supported model formats

The viewer detects the format from the file's **content**, so the extension doesn't matter:

| format | notes |
|---|---|
| `.bin` | the original trainer checkpoint (RRN5 header) or a raw f32 array |
| `.safetensors` | F32 / F16 / BF16 / F64 tensors are editable; other dtypes are left untouched |
| `.pt` / `.pth` / `.ckpt` | `torch.save` zip checkpoints, incl. PyTorch-Lightning (`state_dict` is used, optimizer state is left alone) |

How it works: every float tensor is laid end to end as one stream, weight before bias per
layer (the same order as PyTorch's `Conv2d` `[out, in, 3, 3]` weights), and addressed with the
usual `/layer/out/in`. A stack of 3×3 conv layers maps onto the grid exactly. Anything else
(transformers, MLPs, ...) is shown as a flat grid padded with zeros — scripts like
`/*/*/* -> prune 0.3` still work, but the layer/channel numbers no longer mean model layers.

Saving **patches the original file**: only values you actually changed are rewritten (F16/BF16
are rounded back), and everything else — non-float tensors, metadata, optimizer state — stays
byte-identical. Saving keeps the format you loaded, `--apply` without `--out` overwrites the
input file (use `--out` to keep it), and `import "model.safetensors"` works in scripts.

Not supported: TensorFlow `.ckpt`, pre-1.6 (non-zip) torch files (re-save once with a modern
PyTorch), compressed zips, GGUF/ONNX, and whole-model pickles that aren't a state dict.

Handy: `modelviewer --info model.safetensors` lists the tensors found. `make_test_models.py`
writes small test files for every format (`--self-check` also verifies the zip/CRC maths).

## Named tensors (new)

Models that aren't a stack of 3x3 convolutions are addressed by tensor name:

```
tensor "*.mlp.down_proj.weight" -> prune 0.2
tensor "model/layers/0..31/self_attn/q_proj" -> describe
tensor "*.q_proj.weight" -> per row -> norm
```

Patterns support `*`, `?`, `(a|b)`, `(0..31)` ranges and a `/` hierarchy, and a module prefix
selects its weight and bias. Inside `map`/`keep` you get `$name`, `$row`, `$col`, `$index`.
See `tensor_demo.weave`, and `modelviewer --info <file>` to list a file's tensor names.

## Receipts: reproducible, verifiable edits (new)

A receipt records an edit: the script, the SHA-256 of every input, and the SHA-256 of the saved
result. Anyone with the original model can replay it and confirm they get the same bytes.

- **Weave: Run, Apply and Save Receipt** saves the edited model to a new file plus `<file>.weave-receipt.json`.
- **Weave: Verify Receipt...** replays a receipt and prints `RESULT: PASS` or `RESULT: FAIL`.
- Command line: `--receipt <file>` with `--run --apply --out`, `--verify <receipt>`, `--diff <a> <b>`, `--info <file>` (adds sha256).

## Manual install (no build step)

You can also just copy this whole `weave-language` folder into your VS Code
extensions directory:

```
%USERPROFILE%\.vscode\extensions\weave-language-0.4.0
```

then restart VS Code.
