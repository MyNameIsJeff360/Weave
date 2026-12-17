#!/usr/bin/env python3
"""Independent numpy replay of receipt_demo.weave / tensor_demo.weave on test_conv.safetensors.
Gives the numbers the compiled tool SHOULD print, so a real run can be compared line by line.
Usage: python3 reproduce_demo.py [path/to/test_conv.safetensors]"""
import json, struct, sys
import numpy as np
path = sys.argv[1] if len(sys.argv) > 1 else "test_conv.safetensors"
raw = open(path, "rb").read()
n = struct.unpack("<Q", raw[:8])[0]; hdr = json.loads(raw[8:8+n]); data0 = 8 + n
def get(name):
    a, b = hdr[name]["data_offsets"]; return np.frombuffer(raw[data0+a:data0+b], "<f4").copy().reshape(hdr[name]["shape"])
order = [f"layers.{l}.{k}" for l in range(3) for k in ("weight", "bias")]     # weight before bias (module order)
T = {k: get(k) for k in order}
flat0 = np.concatenate([T[k].ravel() for k in order]); print("total values:", flat0.size)
out = []
def say(s): print(s); out.append(s)
# ---------- receipt_demo.weave
W = {k: v.copy() for k, v in T.items()}
sel = np.concatenate([W["layers.0.weight"].ravel(), W["layers.1.weight"].ravel()])
k = int(np.floor(0.3 * sel.size)); idx = np.argsort(np.abs(sel), kind="stable")[:k]
sel[idx] = 0
W["layers.0.weight"] = sel[:144].reshape(4, 4, 3, 3); W["layers.1.weight"] = sel[144:].reshape(4, 4, 3, 3)
chg_prune = int((np.concatenate([W["layers.0.weight"].ravel(), W["layers.1.weight"].ravel()]) != np.concatenate([T["layers.0.weight"].ravel(), T["layers.1.weight"].ravel()])).sum())
bias_keys = [f"layers.{l}.bias" for l in range(3)]
for b in bias_keys:
    W[b] = (np.round(W[b] / np.float32(0.05)).astype(np.float32) * np.float32(0.05)).astype(np.float32)
chg_q = int(sum((W[b] != T[b]).sum() for b in bias_keys))
flat1 = np.concatenate([W[k].ravel() for k in order])
say("=== receipt_demo.weave ===")
say(f'prune 0.3 over layers.0/1 weights ({sel.size} values): {chg_prune} values changed   (floor(0.3*{sel.size}) = {k})')
say(f'quantize 0.05 over all biases: {chg_q} values changed')
say(f"rms movement: {np.sqrt(np.mean((flat1 - flat0) ** 2)):.5f}   (over all {flat0.size} values)")
# ---------- expected --diff table (base vs edited)
say("\n=== expected  modelviewer --diff test_conv.safetensors edited.safetensors ===")
say(f"{'tensor':<52} {'changed':>10} {'of':>10} {'rms delta':>12} {'max |delta|':>12}")
tot = touched = 0
for k_ in order:
    d = (W[k_] - T[k_]).ravel().astype(np.float64); ch = int((d != 0).sum())
    if ch:
        say(f"{k_:<52} {ch:>10} {T[k_].size:>10} {np.sqrt(np.mean(d[d != 0]**2)):>12.3e} {np.abs(d).max():>12.3e}"); tot += ch; touched += 1
say(f"{tot} values changed in {touched} of {len(order)} tensors")
# ---------- tensor_demo.weave
say("\n=== tensor_demo.weave ===")
say("tensors(\"*\") = " + str(order)); say("shape(layers.0.weight) = " + str(list(T["layers.0.weight"].shape)))
say("*.bias -> per tensor -> rms: " + ", ".join(f"{np.sqrt(np.mean(T[b].astype(np.float64)**2)):.6g}" for b in bias_keys))
w2 = T["layers.2.weight"].reshape(4, -1).astype(np.float64)
say("layers.2.weight -> per row -> norm: " + ", ".join(f"{np.linalg.norm(r):.6g}" for r in w2))
w0 = T["layers.0.weight"].copy().reshape(4, -1); rows01 = w0[:2].astype(np.float64)
say(f"map pick($row < 2, 0, $w) on layers.0.weight: {int((rows01 != 0).sum())} values changed")
say(f"rms change (since \"start\") on layers.0.weight: {np.sqrt(np.sum(rows01**2) / w0.size):.5f}")
open("expected_demo_outputs.txt", "w").write("\n".join(out) + "\n")
