#!/usr/bin/env python3
"""Verification experiments for the Weave paper.

IMPORTANT: these run PYTHON TRANSLITERATIONS of the algorithms in formats.rs / main.rs
against independent references (numpy, zipfile, exact arithmetic). They validate the
algorithms and arithmetic, NOT the Rust compilation. Results go to results.json.
Usage: python3 experiments.py
"""
import io, json, struct, sys, time, zipfile, zlib, itertools, re
import numpy as np

R = {}
rng = np.random.default_rng(12345)

# ------------------------------------------------------------------ E1: dtype codecs
def f16_to_f32(h):
    h = h.astype(np.uint32)
    s = (h >> 15) & 1; e = (h >> 10) & 0x1f; m = h & 0x3ff
    out = np.zeros_like(h)
    z = (e == 0) & (m == 0)
    sub = (e == 0) & (m != 0)
    inf = e == 0x1f
    nor = ~(z | sub | inf)
    out[z] = s[z] << 31
    # subnormal: normalise (loop mirrors the Rust while-loop)
    for idx in np.nonzero(sub)[0]:
        e2 = 127 - 15 + 1; m2 = int(m[idx])
        while m2 & 0x400 == 0: m2 <<= 1; e2 -= 1
        out[idx] = (int(s[idx]) << 31) | (e2 << 23) | ((m2 & 0x3ff) << 13)
    out[inf] = (s[inf] << 31) | 0x7f800000 | (m[inf] << 13)
    out[nor] = (s[nor] << 31) | ((e[nor] + 127 - 15) << 23) | (m[nor] << 13)
    return out.view(np.float32)

def f32_to_f16(f):
    x = f.view(np.uint32).astype(np.int64)
    res = np.zeros(len(x), dtype=np.int64)
    s = (x >> 16) & 0x8000
    e = (x >> 23) & 0xff
    m = x & 0x7fffff
    ne = e - 127 + 15
    nan_inf = e == 0xff
    res[nan_inf] = s[nan_inf] | 0x7c00 | np.where(m[nan_inf] != 0, 0x200, 0)
    ovf = ~nan_inf & (ne >= 0x1f)
    res[ovf] = s[ovf] | 0x7c00
    sub = ~nan_inf & ~ovf & (ne <= 0)
    under = sub & (ne < -10)
    res[under] = s[under]
    sm = sub & ~under
    if sm.any():
        mm = m[sm] | 0x800000
        shift = (14 - ne[sm]).astype(np.int64)
        r = mm >> shift
        rem = mm & ((1 << shift) - 1)
        half = 1 << (shift - 1)
        r = r + ((rem > half) | ((rem == half) & ((r & 1) == 1)))
        res[sm] = s[sm] | r
    nor = ~nan_inf & ~ovf & ~sub
    r = s[nor] | (ne[nor] << 10) | (m[nor] >> 13)
    rem = m[nor] & 0x1fff
    r = r + ((rem > 0x1000) | ((rem == 0x1000) & ((r & 1) == 1)))
    res[nor] = r
    return (res & 0xffff).astype(np.uint16)

def bf16_to_f32(h): return (h.astype(np.uint32) << 16).view(np.float32)

def f32_to_bf16(f):
    x = f.view(np.uint32).astype(np.uint64)
    nan = np.isnan(f)
    lsb = (x >> 16) & 1
    r = (((x + 0x7fff + lsb) & 0xffffffff) >> 16).astype(np.uint16)
    r[nan] = ((x[nan] >> 16) | 0x40).astype(np.uint16)
    return r

def e1():
    out = {}
    allh = np.arange(65536, dtype=np.uint16)
    ref = allh.view(np.float16).astype(np.float32)
    mine = f16_to_f32(allh)
    nanmask = np.isnan(ref)
    out["f16_decode_patterns"] = 65536
    out["f16_decode_mismatches"] = int((mine.view(np.uint32)[~nanmask] != ref.view(np.uint32)[~nanmask]).sum()
                                         + (np.isnan(mine) != nanmask).sum())
    back = f32_to_f16(mine)
    out["f16_roundtrip_mismatches_nonNaN"] = int((back[~nanmask] != allh[~nanmask]).sum())
    out["f16_roundtrip_NaN_stays_NaN"] = bool(np.isnan(back[nanmask].view(np.float16)).all())
    # encode: random float32 bit patterns + concentrated sampling around f16 range/subnormals/ties
    n = 4_000_000
    a = rng.integers(0, 2**32, n, dtype=np.uint64).astype(np.uint32).view(np.float32)
    b = (rng.standard_normal(n) * 10.0 ** rng.uniform(-9, 5, n)).astype(np.float32)
    # exact ties: midpoints between adjacent f16 values
    fin = allh[(allh & 0x7c00) != 0x7c00]
    fin = fin[np.argsort(fin.view(np.float16).astype(np.float32), kind="stable")]
    vals = fin.view(np.float16).astype(np.float64)
    mids = ((vals[:-1] + vals[1:]) / 2).astype(np.float32)
    exact_mid = (mids.astype(np.float64) == (vals[:-1] + vals[1:]) / 2)
    c = np.concatenate([a, b, mids[exact_mid], np.nextafter(mids[exact_mid], np.float32(np.inf)), np.nextafter(mids[exact_mid], np.float32(-np.inf))])
    ref16 = c.astype(np.float16).view(np.uint16)
    mine16 = f32_to_f16(c)
    nn = ~np.isnan(c)
    out["f16_encode_samples"] = int(len(c)); out["f16_tie_cases"] = int(exact_mid.sum())
    out["f16_encode_mismatches_vs_numpy_RNE"] = int((ref16[nn] != mine16[nn]).sum())
    out["f16_encode_NaN_ok"] = bool(np.isnan(mine16[~nn].view(np.float16)).all())
    # bf16: exhaustive decode/roundtrip, encode vs independent nearest-even via sorted table
    allb = np.arange(65536, dtype=np.uint16)
    fb = bf16_to_f32(allb); nb = np.isnan(fb)
    out["bf16_roundtrip_mismatches_nonNaN"] = int((f32_to_bf16(fb)[~nb] != allb[~nb]).sum())
    finite = allb[np.isfinite(fb)]
    fvals = bf16_to_f32(finite).astype(np.float64)
    order = np.argsort(fvals, kind="stable"); fvals = fvals[order]; fpat = finite[order]
    # unique values (+0/-0 sort adjacently); build table
    samp = np.concatenate([(rng.standard_normal(1_000_000) * 10.0 ** rng.uniform(-30, 30, 1_000_000)).astype(np.float32),
                           rng.integers(0, 2**32, 1_000_000, dtype=np.uint64).astype(np.uint32).view(np.float32)])
    samp = samp[np.isfinite(samp) & (np.abs(samp) < 3.3895e38)]  # below overflow threshold of bf16 rounding
    idx = np.searchsorted(fvals, samp.astype(np.float64))
    idx = np.clip(idx, 1, len(fvals) - 1)
    lo, hi = fvals[idx - 1], fvals[idx]
    sv = samp.astype(np.float64)
    dl, dh = sv - lo, hi - sv
    pick_hi = (dh < dl) | ((dh == dl) & ((fpat[idx] & 1) == 0))
    expect = np.where(pick_hi, fpat[idx], fpat[idx - 1])
    got = f32_to_bf16(samp)
    # +0/-0 and sign-of-zero results compare as values
    same = (bf16_to_f32(got).astype(np.float64) == bf16_to_f32(expect).astype(np.float64))
    out["bf16_encode_samples"] = int(len(samp)); out["bf16_encode_mismatches_vs_nearest_even_table"] = int((~same).sum())
    return out

# ------------------------------------------------------------------ E2/E3: layout inference
def candidates(n, cap_layers=4096):
    c = []
    for ch in range(1, 513):
        sz = 9 * ch * ch + ch
        if sz <= n and n % sz == 0 and n // sz <= cap_layers: c.append((n // sz, ch))
    return sorted(c, key=lambda t: abs(t[0] - 7))   # stable, as Rust sort_by_key

def padded_layout(n):
    c = 1
    while True:
        sz = 9 * c * c + c
        nl = (n + sz - 1) // sz
        if nl <= 64: return max(nl, 1), c
        c += 1

def e2():
    out = {}
    total = correct = amb = 0
    wrong_examples = []
    by_L = {}
    for L in range(1, 65):
        for C in range(1, 513):
            n = L * (9 * C * C + C)
            cs = candidates(n)
            total += 1
            ok = bool(cs) and cs[0] == (L, C)
            correct += ok
            if len(cs) > 1: amb += 1
            d = by_L.setdefault(L, [0, 0]); d[0] += ok; d[1] += 1
            if not ok and len(wrong_examples) < 5 and C >= 4: wrong_examples.append((L, C, cs[:3]))
    out["configs_tested(L=1..64,C=1..512)"] = total
    out["default_pick_equals_truth"] = correct
    out["default_pick_accuracy_pct"] = round(100 * correct / total, 2)
    out["configs_with_more_than_one_candidate"] = amb
    out["accuracy_L=7_pct"] = round(100 * by_L[7][0] / by_L[7][1], 2)
    out["accuracy_L_1_to_16_pct"] = round(100 * sum(by_L[l][0] for l in range(1, 17)) / sum(by_L[l][1] for l in range(1, 17)), 2)
    # realistic widths only
    widths = [4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512]
    t = c2 = 0
    for L in range(1, 65):
        for C in widths:
            n = L * (9 * C * C + C); cs = candidates(n); t += 1; c2 += bool(cs) and cs[0] == (L, C)
    out["realistic_widths_accuracy_pct"] = round(100 * c2 / t, 2); out["realistic_widths_configs"] = t
    out["examples_wrong_(L,C,top3)"] = wrong_examples
    # how often does the true (L,C) appear anywhere in the candidate list
    out["truth_always_in_candidate_list"] = all((L, C) in candidates(L * (9 * C * C + C)) for L in range(1, 65) for C in widths)
    # random N: how often does an exact fit exist?
    ns = rng.integers(10_000, 200_000_000, 200_000)
    fit = sum(1 for n in ns[:20000] if candidates(int(n)))
    out["random_N_exact_fit_rate_pct_(n=20000)"] = round(100 * fit / 20000, 3)
    return out

def e3():
    out = {}
    rows = []
    for name, n in [("tiny 12k", 12_345), ("1M params", 1_000_000), ("11M (ResNet-18-ish)", 11_689_512),
                    ("25.6M (ResNet-50-ish)", 25_557_032), ("86M (ViT-B-ish)", 86_567_656), ("124M (GPT-2 small-ish)", 124_439_808),
                    ("355M", 354_823_168), ("1.5B", 1_557_611_200)]:
        nl, c = padded_layout(n); tot = nl * (9 * c * c + c); rows.append((name, n, nl, c, tot - n, round(100 * (tot - n) / n, 3)))
    out["fallback_layout_rows(name,N,layers,channels,pad,pad_pct)"] = rows
    pct = []
    for n in rng.integers(1_000, 3_000_000_000, 5000):
        nl, c = padded_layout(int(n)); tot = nl * (9 * c * c + c); pct.append(100 * (tot - n) / n)
    pct = np.array(pct)
    out["pad_pct_random_N(1e3..3e9)_mean_median_p99_max"] = [round(float(pct.mean()), 3), round(float(np.median(pct)), 3), round(float(np.percentile(pct, 99)), 3), round(float(pct.max()), 3)]
    return out

# ------------------------------------------------------------------ E4: tensor ordering
def natural_key(s):
    return [(0, "", int(t)) if t.isdigit() else (1, t, 0) for t in re.findall(r"\d+|\D+", s)]

def order_names(names):
    def split(n):
        if "." in n:
            p, leaf = n.rsplit(".", 1)
            rank = 0 if leaf in ("weight", "kernel") else 1 if leaf == "bias" else 2
            return (p, rank, leaf)
        return (n, 2, "")
    return sorted(names, key=lambda n: (natural_key(split(n)[0]), split(n)[1], split(n)[2]))

def e4():
    out = {}
    cases = {
        "layers.N.{weight,bias}": lambda i: [f"layers.{i}.weight", f"layers.{i}.bias"],
        "features.N.{weight,bias}": lambda i: [f"features.{i}.weight", f"features.{i}.bias"],
        "model.blocks.N.conv.{weight,bias}": lambda i: [f"model.blocks.{i}.conv.weight", f"model.blocks.{i}.conv.bias"],
        "convN.{weight,bias} (conv1..convN)": lambda i: [f"conv{i+1}.weight", f"conv{i+1}.bias"],
    }
    res = {}
    for k, gen in cases.items():
        ok = True
        for L in (3, 7, 12, 24, 40):
            module_order = list(itertools.chain.from_iterable(gen(i) for i in range(L)))
            alpha = sorted(module_order)                    # what safetensors stores
            ok &= (order_names(alpha) == module_order)
        res[k] = "recovers module order for L in {3,7,12,24,40}" if ok else "FAILS"
        # alphabetical alone
        L = 12; mo = list(itertools.chain.from_iterable(gen(i) for i in range(L)))
        res[k + " [alphabetical only matches module order?]"] = sorted(mo) == mo
    # counter-example: BN tensors between convs (float tensors that join the stream)
    L = 4; names = []
    for i in range(L): names += [f"layers.{i}.conv.weight", f"layers.{i}.conv.bias", f"layers.{i}.bn.weight", f"layers.{i}.bn.bias", f"layers.{i}.bn.running_mean", f"layers.{i}.bn.running_var"]
    got = order_names(sorted(names))
    res["conv+BN interleaved: stream equals [conv.w, conv.b] pairs only?"] = [n for n in got if ".conv." in n] == [n for n in names if ".conv." in n] and len(got) != 2 * L
    out["ordering_results"] = res
    return out

# ------------------------------------------------------------------ E5: in-place patching
def crc(b): return zlib.crc32(b) & 0xffffffff

def make_safetensors(tensors):
    hdr, blobs, off = {}, [], 0
    for name in sorted(tensors):
        arr, dt = tensors[name]; b = arr.tobytes()
        hdr[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}; blobs.append(b); off += len(b)
    h = json.dumps(hdr, separators=(",", ":")).encode(); h += b" " * ((8 - len(h) % 8) % 8)
    return struct.pack("<Q", len(h)) + h + b"".join(blobs), 8 + len(h)

def patch_bytes(raw, slots, flat_new):
    """slots: list of (offset, count, dtype, storage_id|None). Mirrors Container::to_bytes."""
    b = bytearray(raw); pos = 0; touched = set(); changed = 0
    for off, count, dt, sid in slots:
        sz = {"F32": 4, "F16": 2, "BF16": 2}[dt]
        for k in range(count):
            o = off + k * sz; chunk = bytes(b[o:o + sz]); new = flat_new[pos + k]
            if dt == "F32": enc = struct.pack("<f", new)
            elif dt == "F16": enc = f32_to_f16(np.array([new], np.float32)).tobytes()
            else: enc = f32_to_bf16(np.array([new], np.float32)).tobytes()
            if enc != chunk:
                b[o:o + sz] = enc; touched.add(sid); changed += 1
        pos += count
    return bytes(b), touched, changed

def decode(raw, slots):
    out = []
    for off, count, dt, sid in slots:
        if dt == "F32": out.append(np.frombuffer(raw, "<f4", count, off))
        elif dt == "F16": out.append(np.frombuffer(raw, "<f2", count, off).astype(np.float32))
        else: out.append(bf16_to_f32(np.frombuffer(raw, "<u2", count, off)))
    return np.concatenate(out)

def e5():
    out = {}
    L, C = 7, 32
    S = 9 * C * C + C
    rows = []
    for dt, npdt in [("F32", "<f4"), ("F16", "<f2"), ("BF16", "<u2")]:
        tensors = {}
        for l in range(L):
            w = rng.standard_normal((C, C, 3, 3)).astype(np.float32); bb = rng.standard_normal(C).astype(np.float32)
            if dt == "F32": tensors[f"layers.{l}.weight"] = (w.astype(npdt), dt); tensors[f"layers.{l}.bias"] = (bb.astype(npdt), dt)
            elif dt == "F16": tensors[f"layers.{l}.weight"] = (w.astype(npdt), dt); tensors[f"layers.{l}.bias"] = (bb.astype(npdt), dt)
            else: tensors[f"layers.{l}.weight"] = (f32_to_bf16(w.ravel()).reshape(w.shape), dt); tensors[f"layers.{l}.bias"] = (f32_to_bf16(bb), dt)
        raw, data_start = make_safetensors(tensors)
        hdr = json.loads(raw[8:data_start])
        order = order_names([k for k in hdr if k != "__metadata__"])
        slots = []
        for nme in order:
            a, b_ = hdr[nme]["data_offsets"]; cnt = (b_ - a) // {"F32": 4, "F16": 2, "BF16": 2}[dt]
            slots.append((data_start + a, cnt, dt, None))
        flat = decode(raw, slots)
        assert len(flat) == L * S
        # I1: no-edit save is byte identical
        same, t, ch = patch_bytes(raw, slots, flat)
        i1 = (same == raw) and ch == 0
        for e in (1, 100, 5000):
            new = flat.copy(); idx = rng.choice(len(flat), e, replace=False); new[idx] = new[idx] + rng.standard_normal(e).astype(np.float32) * 0.5 + 0.37
            res, t, ch = patch_bytes(raw, slots, new)
            diff = [i for i in range(len(raw)) if raw[i] != res[i]] if e <= 100 else None
            nd = int(np.count_nonzero(np.frombuffer(raw, np.uint8) != np.frombuffer(res, np.uint8)))
            hdr_same = res[:data_start] == raw[:data_start]
            back = decode(res, slots)
            # every untouched element identical; touched equal to dtype-rounded new
            untouched = np.ones(len(flat), bool); untouched[idx] = False
            u_ok = bool((back[untouched].view(np.uint32) == flat[untouched].view(np.uint32)).all())
            rows.append({"dtype": dt, "edited_values": e, "changed_values_in_file": ch, "differing_bytes": nd,
                         "bytes_per_value": {"F32": 4, "F16": 2, "BF16": 2}[dt], "header_identical": hdr_same,
                         "untouched_bit_identical": u_ok, "noedit_roundtrip_identical": i1})
    out["safetensors_patch_rows"] = rows
    # torch zip: patch + CRC with zipfile as the external oracle
    sys.path.insert(0, "/home/claude/out")
    import make_test_models as M
    rebuild, FS = M._fake_torch()
    import pickle
    from collections import OrderedDict
    storages = {}
    class T:
        def __init__(self, a): self.a = a; self.k = str(len(storages)); storages[self.k] = a.tobytes()
        def __reduce__(self): return (rebuild, (M._Storage(self.k, self.a.size), 0, tuple(self.a.shape), tuple(int(s // 4) for s in self.a.strides), False, OrderedDict()))
    class P(pickle.Pickler):
        def persistent_id(self, o):
            if isinstance(o, M._Storage): return ("storage", FS, o.key, "cpu", o.n)
    sd = OrderedDict()
    for l in range(L):
        sd[f"layers.{l}.weight"] = T(rng.standard_normal((C, C, 3, 3)).astype("<f4")); sd[f"layers.{l}.bias"] = T(rng.standard_normal(C).astype("<f4"))
    buf = io.BytesIO(); P(buf, protocol=2).dump(sd)
    zb = io.BytesIO()
    with zipfile.ZipFile(zb, "w", zipfile.ZIP_STORED) as z:
        z.writestr("archive/data.pkl", buf.getvalue()); z.writestr("archive/version", b"3\n")
        for k, v in storages.items(): z.writestr(f"archive/data/{k}", v)
    raw = zb.getvalue(); z = zipfile.ZipFile(io.BytesIO(raw))
    ent = {}
    for zi in z.infolist():
        lo = zi.header_offset
        d = lo + 30 + struct.unpack_from("<H", raw, lo + 26)[0] + struct.unpack_from("<H", raw, lo + 28)[0]
        ent[zi.filename] = (d, zi.file_size, lo + 14)
    cd = {}
    p = raw.rfind(b"PK\x01\x02")
    while p != -1:
        n = struct.unpack_from("<H", raw, p + 28)[0]; cd[raw[p + 46:p + 46 + n].decode()] = p + 16; p = raw.rfind(b"PK\x01\x02", 0, p)
    keys = sorted(storages, key=int)
    slots = [(ent[f"archive/data/{k}"][0], len(storages[k]) // 4, "F32", k) for k in keys]
    flat = decode(raw, slots)
    zrows = []
    for e in (0, 1, 50, 3000):
        new = flat.copy()
        if e: idx = rng.choice(len(flat), e, replace=False); new[idx] += 0.25
        res, touched, ch = patch_bytes(raw, slots, new)
        res = bytearray(res)
        for k in touched:
            d, sz, lcrc = ent[f"archive/data/{k}"]; c = struct.pack("<I", crc(bytes(res[d:d + sz])))
            res[lcrc:lcrc + 4] = c; res[cd[f"archive/data/{k}"]:cd[f"archive/data/{k}"] + 4] = c
        res = bytes(res)
        nd = int(np.count_nonzero(np.frombuffer(raw, np.uint8) != np.frombuffer(res, np.uint8)))
        zz = zipfile.ZipFile(io.BytesIO(res)); ok = zz.testzip() is None
        stale = zipfile.ZipFile(io.BytesIO(bytes(bytearray(res)))) # placeholder to keep structure symmetrical
        # negative control: patch WITHOUT refreshing CRCs must be detected by zipfile
        raw_nocrc, t2, _ = patch_bytes(raw, slots, new)
        neg = None
        if e:
            try: neg = zipfile.ZipFile(io.BytesIO(raw_nocrc)).testzip()
            except Exception as ex: neg = type(ex).__name__
        back = decode(res, slots)
        zrows.append({"edited_values": e, "storages_touched": len(touched), "differing_bytes": nd,
                      "expected_max_bytes(4*edits + 8*touched)": 4 * ch + 8 * len(touched),
                      "zipfile.testzip_ok": ok, "values_read_back_ok": bool(np.array_equal(back.view(np.uint32), new.view(np.uint32))),
                      "negative_control_(no CRC refresh)_detected": (neg is not None) if e else None})
    out["torch_zip_patch_rows"] = zrows
    return out

# ------------------------------------------------------------------ E6: reorder equivalence
def dconv(x, w, b, d):
    C, H, W = x.shape; Co = w.shape[0]
    xp = np.pad(x, ((0, 0), (d, d), (d, d)))
    y = np.zeros((Co, H, W), np.float32) + b[:, None, None]
    for ky in range(3):
        for kx in range(3):
            patch = xp[:, ky * d:ky * d + H, kx * d:kx * d + W]
            y += np.einsum("oi,ihw->ohw", w[:, :, ky, kx], patch, optimize=True)
    return y

def forward(ws, bs, dil, x, skip_from_input=False):
    h = x
    for l, (w, b, d) in enumerate(zip(ws, bs, dil)):
        y = dconv(h, w, b, d)
        if l < len(ws) - 1: y = np.maximum(y, 0)
        if skip_from_input and l == 2: y = y + x      # fixed channel-position skip connection
        h = y
    return h

def reorder(ws, bs, l, perm):
    ws = [w.copy() for w in ws]; bs = [b.copy() for b in bs]
    ws[l] = ws[l][perm]; bs[l] = bs[l][perm]
    ws[l + 1] = ws[l + 1][:, perm]
    return ws, bs

def e6():
    out = {}
    C, L, H = 16, 7, 32
    dil = [1, 2, 4, 8, 4, 2, 1]
    ws = [(rng.standard_normal((C, C, 3, 3)) * np.sqrt(2 / (9 * C))).astype(np.float32) for _ in range(L)]
    bs = [(rng.standard_normal(C) * 0.05).astype(np.float32) for _ in range(L)]
    x = rng.standard_normal((C, H, H)).astype(np.float32)
    y0 = forward(ws, bs, dil, x); scale = float(np.abs(y0).max())
    rows = []
    for l in range(L - 1):
        worst = 0.0
        for _ in range(5):
            perm = rng.permutation(C)
            w2, b2 = reorder(ws, bs, l, perm)
            worst = max(worst, float(np.abs(forward(w2, b2, dil, x) - y0).max()))
        rows.append({"layer": l, "max_abs_diff_over_5_random_perms": worst, "relative_to_max_|y|": worst / scale})
    out["output_scale_max_|y|"] = scale
    out["reorder_rows"] = rows
    out["worst_relative_diff_all_layers"] = max(r["relative_to_max_|y|"] for r in rows)
    out["float32_eps"] = float(np.finfo(np.float32).eps)
    # negative controls
    perm = rng.permutation(C)
    ws_b, bs_b = [w.copy() for w in ws], [b.copy() for b in bs]; ws_b[2] = ws_b[2][perm]; bs_b[2] = bs_b[2][perm]   # forgot to rewrite next layer's inputs
    out["control_A_forgot_next_layer_inputs_max_diff"] = float(np.abs(forward(ws_b, bs_b, dil, x) - y0).max())
    ws_c, bs_c = [w.copy() for w in ws], [b.copy() for b in bs]; ws_c[L - 1] = ws_c[L - 1][perm]; bs_c[L - 1] = bs_c[L - 1][perm]
    yc = forward(ws_c, bs_c, dil, x)
    out["control_B_reorder_last_layer_max_diff"] = float(np.abs(yc - y0).max())
    out["control_B_output_is_just_permuted_channels"] = bool(np.allclose(yc, y0[perm], atol=1e-5))
    ys0 = forward(ws, bs, dil, x, skip_from_input=True)
    w2, b2 = reorder(ws, bs, 2, perm)
    out["control_C_fixed_position_skip_max_diff"] = float(np.abs(forward(w2, b2, dil, x, skip_from_input=True) - ys0).max())
    # matching permutation applied to the skip source restores equivalence (permute x channels too, and layer-0 inputs)
    return out

if __name__ == "__main__":
    t0 = time.time()
    for name, fn in [("E1_codecs", e1), ("E2_layout_inference", e2), ("E3_padded_fallback", e3), ("E4_tensor_ordering", e4), ("E5_inplace_patching", e5), ("E6_reorder_equivalence", e6)]:
        t = time.time(); R[name] = fn(); print(f"{name} done in {time.time()-t:.1f}s")
    json.dump(R, open("results.json", "w"), indent=1, default=str)
    print(json.dumps(R, indent=1, default=str))
