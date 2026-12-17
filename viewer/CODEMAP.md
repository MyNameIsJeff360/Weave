# Code map

The viewer started as one large `main.rs`. It is now split by job, so you can find things by what they do.

```
src/
  main.rs            entry point: parses the command line and opens the window
  cli.rs             headless commands: --run, --verify, --diff, --info
  model.rs           the loaded checkpoint, grid layout, loading, and the named-tensor table
  formats.rs         safetensors / PyTorch zip reading and in-place patch writing
  receipt.rs         SHA-256, JSON writing and the receipt record
  stats.rs           summary statistics and kernel norms
  help.rs            the example script and the built-in language reference text
  gui/
    state.rs         window state (which view is open, what is selected)
    views.rs         the painted views: kernels, channels, histogram, architecture, overview
    colors.rs        colour ramps
    highlight.rs     syntax highlighting for the script editor
    app.rs           the per-frame update loop: panels, buttons, file dialogs
  lang/              the Weave language
    lexer.rs         script text -> tokens
    parser.rs        tokens -> statements and expressions
    ast.rs           the syntax tree
    select.rs        selections (which weights) and the actions that can be applied
    edit.rs          the arithmetic of actions: values, kernels, channel permutations
    value.rs         runtime values and how they print, compare and combine
    patterns.rs      tensor-name patterns for  tensor "glob"
    interp/          the interpreter
      mod.rs         state, limits, and the run_script entry points
      selection.rs   selection -> indices, freezing at pipe start, grouping for `per`
      address.rs     resolving /layer/out/in/tap paths
      pipeline.rs    running a pipe: source, stages, frozen selections
      actions.rs     applying actions to a frozen selection
      reads.rs       statistics computed from a selection
      exec.rs        statements: assignments, loops, try, snapshots, import
      expr.rs        expressions and user-defined functions
      builtins.rs    built-in functions
```

Where to look for common changes:

| to change | edit |
|---|---|
| a built-in function | `lang/interp/builtins.rs` (then the help text in `help.rs`) |
| a pipe action (zero, scale, prune ...) | `lang/interp/actions.rs`, and `lang/select.rs` for the action type |
| the language grammar | `lang/parser.rs` (and `lang/lexer.rs` for new tokens) |
| a limit (steps, repeat count, depth) | `lang/interp/mod.rs`, `lang/interp/exec.rs` |
| a file format | `formats.rs`, then `model.rs` |
| a receipt field | `receipt.rs`, and `change_report` in `cli.rs` |
| a window view | `gui/views.rs` |
