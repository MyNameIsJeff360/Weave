//! Text shown in the app: the example script and the built-in language reference.

pub(crate) const EXAMPLE: &str = r##"-- Weave: edit the network by addressing weights, then pipe them through actions.
--   /layer/out/in/tap        or in words:   layer 3 out 5 in 2 tap center
--   Ctrl+Enter runs the script.   Full language guide: the "? Reference" button.

snapshot "start"

-- 1. look around
each l in 0..$depth-1 {
    say "layer {$l}: rms {(/$l -> rms):.4}   zeros {(/$l -> sparsity):.3}"
}

-- 2. one result per channel
norms <- /0 -> per out -> norm
say "weakest out-channel of layer 0:" (argmin($norms)) "norm" (round(min($norms), 4))
say "profile:" bars($norms)

-- 3. a picture of layer 0
/0 -> grid
/0/0/0 -> show
/0 -> hist 10

-- 4. things to try (remove the leading --)
-- /*/*/* -> prune 0.2                                -- drop the smallest 20% of weights
-- /*/*/* -> map sign($w) * max(abs($w) - 0.01, 0)    -- soft threshold
-- layer 1 out 5 in 5 -> set identity
-- /2/0/* -> mix /2/1/* 0.5

d <- /*/*/* -> since "start"
say "total movement (rms): {$d:.5}"
"##;

pub(crate) const HELP: &str = r####"# Weave — the weight-editing language

Weave is a small scripting language built into the viewer for editing a network's
weights by *intent* instead of by numbers. You address weights like files, pipe them
through filters and actions, and use loops, variables and functions when you need
more. Press **Ctrl+Enter** to run, **Dry run** to preview, **Undo** to go back.

```
/2..4/*/* -> small 0.02 -> zero          -- prune tiny weights in layers 2 to 4
layer 3 out 5 in 2 -> set sobelx         -- the same idea, written in words
/*/*/*    -> map sign($w) * max(abs($w) - 0.01, 0)    -- program every weight
```

No model loaded yet? Start the script with `import`, which loads a checkpoint from
disk by itself — no need to drag a `.bin` onto the window first:

```
import "C:/models/latest.bin"          -- forward slashes are easiest on Windows
-- import "C:\\models\\latest.bin"     -- or double the backslashes
/*/*/* -> prune 0.3
```

---------------------------------------------------------------------------------

## 1. How the network is laid out

A model is `depth` **layers**. Every layer is a 3x3 convolution with `width`
channels in and out:

| word        | meaning                                                         |
|-------------|-----------------------------------------------------------------|
| layer       | 0 ... depth-1                                                   |
| out         | output channel of the layer, 0 ... width-1                      |
| in          | input channel, 0 ... width-1                                    |
| tap         | one of the 9 positions of the 3x3 kernel (0..8, row by row)     |
| kernel      | the 9 taps for one (layer, out, in) triple                      |
| bias        | one number per (layer, out)                                     |

Taps are numbered `0 1 2 / 3 4 5 / 6 7 8`; `4` is the center. Names: `center`, `ring`
(all but center), `edges` (1 3 5 7), `corners` (0 2 6 8), `all`, `tl tc tr ml mc mr bl bc br`.

A checkpoint stores four copies of every weight: **raw** (trained), **ema**
(averaged, used for inference), and the two Adam optimizer states. By default every
edit is written to **raw and ema** together. See section 8.

---------------------------------------------------------------------------------

## 2. Addresses: choosing weights

### Path form `/layer/out/in/tap`

```
/3            all weights of layer 3
/3/5          everything feeding out-channel 5 of layer 3
/3/5/2        the one kernel  out 5 <- in 2
/3/5/2/center only the center tap of that kernel
/3/5/bias     the bias of out-channel 5
/*/*/*        every weight in the network
```

Missing trailing parts mean "all". Each part accepts:

| form     | meaning                                   |
|----------|-------------------------------------------|
| `*`      | everything                                |
| `7`      | one index                                 |
| `0..7`   | a range, **both ends included**           |
| `1,4,6`  | a list (no spaces)                        |
| `-1`     | the last one (`-2` second to last, ...)   |
| `$name`  | a variable: `/$l/$o/*`                    |

Ranges and lists combine: `/0..2,5/*/*`.

### Word form

The same addresses in words, easier to read:

```
layer 3 out 5 in 2 tap center
layer 0..2 out [1 4 6]           -- lists use [ ] here, spaces or commas
layer $l out * in $i
layer 3 out 5 bias               -- the bias
```

Parts may come in any order; missing ones mean "all".

### Filters narrow a selection

```
/3/*/* -> small 0.02             -- only weights with |w| < 0.02
```

See section 3.

---------------------------------------------------------------------------------

## 2b. Named tensors: `tensor "glob"`

Models that are not a stack of 3x3 convolutions (transformers, MLPs, diffusion U-Nets) are
addressed by **tensor name** instead of layer/out/in. A `tensor` selection starts a pipe exactly
like `/3/*/*` does, so every filter, action, read, `try`, snapshot and rollback works unchanged.

```
tensor "*.mlp.down_proj.weight" -> prune 0.2
tensor "model/layers/0..31/self_attn/q_proj" -> describe
tensor "model.layers.(0..3).self_attn.(q_proj|k_proj)" -> scale 0.98
tensor ["lm_head.weight" "model.embed_tokens.weight"] -> describe
```

```
*              any run of characters, dots included
?              exactly one character
(a|b|c)        alternatives
(0..31)        integer range, inclusive;  (0..2,5) mixes ranges and single numbers
a|b            at top level: the union of two patterns
/              hierarchy: model/layers/0..31/x  means  model.layers.(0..31).x
```

A pattern matches a whole name **or any dotted prefix of it**, so a module path such as
`model.layers.3.self_attn.q_proj` selects both its `.weight` and its `.bias`.

Inside `map` and `keep` you also get `$name` (tensor name), `$row`, `$col` (rows run over the
first axis; for a 4-D conv weight a row is one output filter) and `$index` (flat index inside the
tensor). For a vector (bias, norm weight) `$row` is the element index and `$col` is 0.

Helpers: `tensors("pattern")` lists matching names, `shape("name")` gives the dimensions.

```
say tensors("*layers.0.*")
tensor "*.down_proj.weight" -> per tensor -> rms          -- one number per tensor
tensor "*.q_proj.weight" -> per row -> norm               -- one number per output row
tensor "*.o_proj.weight" -> map pick($row < 8, 0, $w)     -- zero the first 8 rows
```

Native `.bin` models are presented as `layers.N.weight` / `layers.N.bias`, so the same patterns work
there. Notes: `weak`/`strong` and the kernel actions are for 3x3 grid paths; a `tensor` selection is
held as an index list, so selecting a very large model in one go needs a lot of memory.

## 3. Pipes: `source -> stage -> stage`

Every weight statement is a pipe. The **source** is an address (or a variable
holding one). Each `->` adds a stage. A pipe may continue on the next line:

```
/2..4/*/*
    -> small 0.02
    -> zero
```

A stage is a **filter** (narrows the selection), an **action** (changes weights),
a **read** (computes a number) or a **modifier**. Actions and reads may follow each
other. A pipe ending in a read gives a number (or a list); ending in a filter gives
a selection you can store: `weak <- /*/*/* -> weak 0.05`.

At the top level of a script every pipe prints a one-line result
(`... -> 128 values changed` or `... = 0.0123`). Inside loops and functions use `say`.

### 3.1 Filters

| filter              | keeps                                                   |
|---------------------|---------------------------------------------------------|
| `small t`           | weights with  \|w\| < t                                  |
| `big t`             | weights with  \|w\| > t                                  |
| `pos` / `neg`       | positive / negative weights                             |
| `weak t`            | whole kernels whose L2 norm is below t                  |
| `strong t`          | whole kernels whose L2 norm is above t                  |
| `where abs < 0.1`   | `abs`, `w` or `norm` compared with `<` or `>`            |
| `keep <expr>`       | weights for which the expression is true (section 4)    |

Several filters combine with *and*. Filters are evaluated when the pipe starts, so
`-> small 0.1 -> zero` zeroes exactly the weights that were small before the edit.

### 3.2 Actions

| action                    | effect                                                           |
|---------------------------|------------------------------------------------------------------|
| `zero`                    | set to 0                                                         |
| `set v`  or  `= v`        | set to v                                                         |
| `scale v` or `* v`        | multiply                                                         |
| `add v` or `+ v`, `- v`   | add / subtract                                                   |
| `/ v`                     | divide                                                           |
| `clamp lo hi`             | limit to a range                                                 |
| `noise s`                 | add gaussian noise of std s (deterministic per script line)      |
| `randomize s`             | replace by gaussian noise of std s                               |
| `quantize step`           | round to multiples of step                                       |
| `rescale t`               | scale the selection so its rms becomes t                         |
| `demean`                  | subtract the mean of the selection                               |
| `standardize`             | subtract mean, divide by std                                     |
| `prune f`                 | zero the smallest fraction f (0..1) by magnitude: `prune 0.3`    |
| `map <expr>`              | write a computed value into every weight (section 4)             |
| `copy /1/2/*`             | overwrite with another selection of the same size                |
| `mix /1/2/* t`            | blend: w = w*(1-t) + other*t, t in 0..1                          |
| `forget`                  | reset Adam state (moments) for the selection                     |

**Kernel actions** work on whole 3x3 kernels (they ignore `tap`, and only accept
`weak`/`strong` filters):

| action                              | effect                                             |
|-------------------------------------|----------------------------------------------------|
| `set identity` / `box` / `gauss` / `sobelx` / `sobely` / `laplacian` / `sharpen` / `edge`  [gain] | write a preset kernel |
| `set [0 1 0 1 -4 1 0 1 0]`          | write 9 explicit numbers                           |
| `unit [len]`                        | rescale each kernel to L2 length len (default 1)   |
| `flip x`  /  `flip y`               | mirror                                             |
| `rot 90` (`180`, `270`)             | rotate clockwise                                   |
| `transpose`                         | swap rows and columns                              |
| `smooth t`                          | blend each kernel toward its mean (t in 0..1)      |
| `topk n`                            | keep the n largest taps per kernel, zero the rest  |

**Structure actions** change *channel order* without changing what the network
computes (they also rewrite the next layer's inputs, and every tensor):

```
/2 -> swap 3 9                   -- swap out-channels 3 and 9 of layer 2
/2 -> reorder [2 0 1 ...]        -- full permutation: new channel k = old channel list[k]
```

The last layer is never reordered (its channels are the output).

### 3.3 Reads

| read              | result                                                    |
|-------------------|-----------------------------------------------------------|
| `count`           | number of selected values                                 |
| `mean std rms`    | statistics                                                |
| `min max amax`    | extremes (`amax` = largest magnitude)                     |
| `norm`            | L2 norm       `l1` = sum of magnitudes   `sum`            |
| `absmean median`  | mean magnitude, median value                              |
| `sparsity`        | fraction of weights with \|w\| < 1e-4                      |
| `quantile q`      | magnitude at quantile q (0..1)                            |
| `since "name"`    | rms change compared with a snapshot (section 7)           |
| `vals`            | the values as a list                                      |

Printing helpers (they print and give no value):

| stage            | prints                                                             |
|------------------|--------------------------------------------------------------------|
| `show`           | the values; a 3x3 grid for one kernel                              |
| `describe`       | one summary line                                                   |
| `hist [bins]`    | a text histogram                                                   |
| `grid`           | out x in matrix of kernel norms drawn with shading characters      |

### 3.4 Grouping: `per`

`per` turns a read into one result per group, as a list:

```
norms <- /3 -> per out -> norm          -- 24 numbers, one per out-channel
/3 -> per in  -> rms                    -- per input channel
/*/*/* -> per layer -> rms              -- per layer
/3 -> per kernel -> norm                -- per (out, in) kernel, out-major order
tensor "*.q_proj.weight" -> per row -> norm   -- per matrix row (tensor selections only)
```

`per tensor`, `per row` and `per col` work on `tensor` selections (section 2b). `per` must be followed by a read.

### 3.5 Modifiers: `on` and `from`

```
/3 -> on ema -> zero            -- write only the EMA weights in this pipe
/3 -> from ema -> rms           -- read the EMA weights instead of raw
```

They last for one pipe. `use` sets the default for the whole script (section 7).

---------------------------------------------------------------------------------

## 4. Programming individual weights: `map` and `keep`

`map` and `keep` take a full expression that is evaluated **once per selected
weight**. Inside it these variables describe the weight:

| variable  | meaning                                             |
|-----------|-----------------------------------------------------|
| `$w`      | the current value                                   |
| `$layer`  | its layer                                           |
| `$out`    | its output channel                                  |
| `$in`     | its input channel (-1 for a bias)                   |
| `$tap`    | its tap 0..8 (-1 for a bias)                        |

Your own variables stay visible. Examples:

```
/*/*/* -> map $w * (1 - 0.02 * $layer)                 -- deeper layers decay more
/2/*/* -> map sign($w) * max(abs($w) - 0.01, 0)        -- soft threshold
/2/*/* -> map pick($w > 0, $w, 0.1 * $w)               -- leaky: shrink negatives
/3/*/*/center -> keep $out == $in -> = 1               -- diagonal center taps = 1
/*/*/* -> keep $out < 8 and abs($w) < 0.05 -> zero
```

`keep` freezes the selection at that moment (later stages see exactly those weights).
Kernel actions cannot follow `keep`. `map` writes raw and ema separately, each
using its own `$w`.

---------------------------------------------------------------------------------

## 5. Values and expressions

### Variables

```
thr <- 0.02            -- store with  name <- value
/*/*/* -> small $thr -> zero     -- use as $name
```

Built in: `$depth $width $params $step $pi $e`. Variables made inside a function are
local to it; functions can read global variables.

### Types

| type        | examples                                                          |
|-------------|-------------------------------------------------------------------|
| number      | `3`  `-0.5`  `1e-3`                                               |
| text        | `"hello"`  (escapes: `\n \t \" \\`)                               |
| true/false  | `true` `false`                                                    |
| list        | `[1 2 3]`  `[1, 2, 3]`  `0..9` (inclusive)                        |
| selection   | `/3/*/*`  `layer 3`  - made by addresses and filters              |
| kernel      | `kernel("sobelx")`, `kernel([0 1 0 1 -4 1 0 1 0])`                |

Bare words in argument position are plain names: `set sobelx`, `flip x`, `on ema`.
Variables **always** carry a `$`.

### Operators (highest first)

```
^                      power (right associative)
- (unary)
* / %
+ -
..                     inclusive range:  0..9
== != < > <= >=        (no chaining: a < b < c is not allowed)
not
and
or
```

`and`/`or` give back one of their operands and skip the right side when decided.
Kernels support `+ -` with kernels and `* /` with numbers.

### Lists and text

```
xs <- [10 20 30]
say $xs[0] $xs[-1] $xs[0..1]     -- 10 30 [10 20]
```

Indexing needs **no space** before `[` (`$xs[1]`, not `$xs [1]`). Negative indices
count from the end.

Text with values inside, using `{ }`:

```
say "layer {$l}: rms {(/$l -> rms):.4}"      -- {expr}  or  {expr:.N} for N decimals
say "braces: {{ }}"                          -- literal braces
```

Inside braces write full expressions, variables as `$name`, pipes in parentheses.

---------------------------------------------------------------------------------

## 6. Control flow and functions

```
each l in 0..$depth-1 { ... }            -- loop over a list or range
each i, x in $list { ... }               -- index and value
repeat 5 { ... }
while $x < 10 { ... }
until $x >= 10 { ... }                   -- repeats until the condition is true
stop                                     -- leave the loop
skip                                     -- next iteration

when $x > 3 { ... } otherwise when $x > 1 { ... } otherwise { ... }

try { ... } rescue { say "failed: {$error}" }
```

`try` rolls back every weight edit made inside it if something fails, then runs
`rescue` (optional) with the message in `$error`.

```
to soften lay amount {                   -- define before use
    /$lay/*/* -> big 0.5 -> * (1 - $amount)
    give 1                               -- optional result
}
soften(3, 0.1)                           -- call with parentheses and commas
```

Functions may call each other and themselves (depth limit 40).

`expect $x > 0 "x must be positive"` stops the script with a message if false.
A script that runs more than 3 million steps is stopped (endless loop guard).

---------------------------------------------------------------------------------

## 7. Statements

| statement              | meaning                                                          |
|------------------------|------------------------------------------------------------------|
| `name <- expr`         | store a value                                                    |
| `say a b "text" (expr)`| print; items are separated by spaces, use parentheses for math   |
| `snapshot "name"`      | remember all weights                                             |
| `restore "name"`       | put them back                                                    |
| `import "path"`        | load a model file (`.bin`, `.safetensors`, `.pt`/`.pth`/`.ckpt`), replacing the one currently open (works even if none is loaded yet) |
| `use raw` / `ema` / `both` | which weights edits write to (default both)                  |
| `sync ema` / `sync raw`| copy raw into ema / ema into raw                                 |
| `expect cond "msg"`    | abort if false                                                   |
| `give v`, `stop`, `skip` | function result / leave loop / next iteration                  |

---------------------------------------------------------------------------------

## 8. Raw, EMA and Adam

Inference uses **ema**; training continues from **raw** with the Adam moments. When
you edit with the default (`use both`) both copies receive the edit. Choose with
`use raw`, `use ema` or per pipe with `on`. Edits that change raw leave the Adam
moments untouched; use `-> forget` on the same selection if you want to restart the
optimizer there. Reads use raw unless you write `from ema`.

---------------------------------------------------------------------------------

## 9. Built-in functions

| function                      | result                                              |
|-------------------------------|-----------------------------------------------------|
| `abs sqrt exp log floor ceil sin cos tanh int sign` | numbers (`int` truncates)         |
| `round(x)` `round(x, n)`      | rounding                                            |
| `pow(a, b)` `clamp(x, lo, hi)`| math                                                |
| `min(a, b ...)` `max(...)`    | also accept one list                                |
| `sum avg sorted argmax argmin`| list math (`sorted` ascending)                      |
| `argsort(list)`               | indices that would sort the list ascending          |
| `len(x)`                      | length of list / text / selection                   |
| `at(list, i)`  `first` `last` | element access                                      |
| `push(list, x)` `reverse(list)` `slice(list, a, b)` `has(list, x)` | list helpers   |
| `join(list, sep)` `str(x)` `pad(x, n)` | text; `pad` right-aligns for n>0, left-aligns for n<0 |
| `bars(list)`                  | a sparkline of block characters                     |
| `pick(cond, a, b)`            | a if cond else b (both are evaluated)               |
| `rand()` `randn()` `seed(n)`  | uniform / gaussian random numbers                   |
| `kernel("name")` `kernel([9 numbers])` | a kernel value                             |

---------------------------------------------------------------------------------

## 10. The editor

| control                | action                                                      |
|------------------------|-------------------------------------------------------------|
| Run (Ctrl+Enter)       | run and apply (undoable)                                    |
| Dry run                | run on a copy, show what would change, apply nothing        |
| Undo / Revert to loaded| step back / return to the file as loaded                    |
| insert selection       | writes `/l/o/i -> show` for the kernel you clicked in the grid |
| Save edited model      | writes the edited checkpoint in the format it was loaded from (.bin / .safetensors / .pt / .ckpt) |
| Output panel           | select text, Ctrl+A / Ctrl+C, or use **Copy output**       |
| tensor dropdown        | choose **Edits (current - loaded)** to see every change as a heatmap |

Scripts are saved as `.weave` files (drag one onto the window to load it).
A script is all-or-nothing: an error anywhere changes nothing, and the message shows
the line number and the offending line.

---------------------------------------------------------------------------------

## 10b. Receipts: reproducible, checkable edits

A **receipt** is a small JSON file that records an edit: the full script, the SHA-256 of every input
model, and the SHA-256 of the saved result. Anyone with the original model can replay it and check
that exactly the same bytes come out - so a shared edited model is no longer "trust me".

```
modelviewer --run edit.weave --model base.safetensors --apply --out edited.safetensors --receipt edited.receipt.json
modelviewer --verify edited.receipt.json                      -- replay from the original and compare
modelviewer --verify edited.receipt.json --output edited.safetensors   -- also check the shipped file
modelviewer --diff base.safetensors edited.safetensors        -- per-tensor summary of what changed
modelviewer --info model.safetensors                          -- tensor list and sha256
```

`--verify` prints [ok]/[FAIL] lines and `RESULT: PASS` or `RESULT: FAIL` (exit code 0 or 1, so it works
in scripts and CI). `--receipt` needs `--apply` and a **new** `--out` file, because the original must
survive for replay. Paths in a receipt are relative to where the script ran; use `--root dir` when
verifying from elsewhere. Replay is bit-exact on the same platform and build; scripts that use
`exp`, `log`, `sin`, `cos`, `tanh` or `pow` can differ in the last bit across platforms, so add
`--tolerance 1e-6 --output edited.safetensors` for cross-machine checks.

## 11. Cookbook

**Load a checkpoint from a script, with nothing dragged onto the window**
```
import "C:/models/latest.bin"
/*/*/* -> describe
```

**Remove the weakest 30% of weights everywhere**
```
/*/*/* -> prune 0.3
```

**Silence dead-looking channels** (skip the last layer)
```
each l in 0..$depth-2 {
    n <- /$l -> per out -> norm
    each o, v in $n {
        when $v < 0.1 {
            /$l/$o -> zero
            /$l/$o/bias -> = 0
        }
    }
}
```

**Sort a layer's channels by importance** (network output unchanged)
```
n <- /2 -> per out -> norm
/2 -> reorder reverse(argsort($n))
```

**Turn a layer into a pass-through**
```
/3/*/* -> zero
/3/*/bias -> zero
layer 3 in * tap center -> keep $out == $in -> = 1
```

**Quantize and measure the damage**
```
snapshot "full"
/*/*/* -> quantize 0.05
d <- /*/*/* -> since "full"
say "rms error from quantizing: {$d:.5}"
```

**Blend two channels** (a 50/50 merge of channel 1 into 0)
```
/2/0/* -> mix /2/1/* 0.5
```

**Experiment, then undo it** (nothing applied)
```
snapshot "a"
/*/*/* -> scale 1.1
say "weights now: {(/*/*/* -> rms):.4}"
restore "a"
```

**Try something that might fail**
```
try { /5/0/0 -> set sobelx } rescue { say "skipped: {$error}" }
```

---------------------------------------------------------------------------------

## 12. Common errors

| message                                          | cause / fix                                        |
|--------------------------------------------------|----------------------------------------------------|
| `unknown command 'x'`                            | misspelled command; store values with `name <- v`  |
| `$x has no value yet`                            | variable used before `x <- ...`                    |
| `layer 9 is out of range`                        | index beyond depth/width (valid: 0..n-1 or -1..-n) |
| `kernel actions only work with weak/strong`      | `set identity`, `unit`, `flip`... can't follow `small`/`keep` |
| `'per' must be followed by a read`               | put `norm`, `rms`, ... after `per out`             |
| `the left side of '->' must be a weight path`    | start the pipe with `/...`, `layer ...` or a selection variable |
| `expected numbers, got a text`                   | you wrote `norms` instead of `$norms` in a function call |
| `one statement per line`                         | two statements on a line; split them               |

---------------------------------------------------------------------------------

## 13. Grammar (summary)

```
program    = { statement }
statement  = name "<-" expr | "say" {atom} | pipe | control | definition | keyword-stmt
pipe       = source { "->" stage }
source     = path | namedpath | $variable
path       = "/" part { "/" part }            part = "*" | n | a..b | list | $v | tapname | "bias"
namedpath  = ("layer"|"out"|"in"|"tap") selector { ("layer"|"out"|"in"|"tap"|"bias") [selector] }
stage      = verb { atom } | ("+"|"-"|"*"|"/"|"=") atom | ("map"|"keep") expr | "per" word
control    = "each" name ["," name] "in" expr block | "repeat" expr block | "while" expr block
           | "until" expr block | "when" expr block { "otherwise" "when" expr block } ["otherwise" block]
           | "try" block ["rescue" block]
definition = "to" name { name } block
block      = "{" { statement } "}"
expr       = or ; or = and {"or" and} ; and = not {"and" not} ; not = ["not"] cmp
cmp        = range [("=="|"!="|"<"|">"|"<="|">=") range] ; range = add [".." add]
add        = mul {("+"|"-") mul} ; mul = pow {("*"|"/"|"%") pow} ; pow = unary ["^" pow]
unary      = ["-"] primary ; primary = number | text | $var{[expr]} | name(args) | (expr) | [list] | pipe
```
Comments start with `--` and run to the end of the line.
"####;
