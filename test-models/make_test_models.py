#!/usr/bin/env python3
"""Writes tiny test checkpoints (no torch / safetensors packages needed) so you can try
the viewer on every supported format:

    test_conv.safetensors   F32 conv stack that fits the viewer grid exactly (3 layers x 4 ch)
    test_conv.pt            the same weights as a torch.save()-style zip checkpoint
    test_lightning.ckpt     Lightning-style {'state_dict': ..., 'optimizer_states': ...}
    test_mixed.safetensors  F16 + BF16 + int64 tensors (not a conv grid -> padded flat view)

Then:  modelviewer --info test_conv.pt
       modelviewer --run edit.weave --model test_conv.pt --apply --out edited.pt
Run with --self-check to verify zip offsets / CRC patching against Python's zipfile.
"""
import json, struct, sys, zipfile, io, pickle, types, zlib
import numpy as np

C, NL = 4, 3
rng = np.random.default_rng(0)

def conv_state():
    sd = {}
    for l in range(NL):
        sd[f"layers.{l}.weight"] = rng.standard_normal((C, C, 3, 3)).astype("<f4")
        sd[f"layers.{l}.bias"] = rng.standard_normal((C,)).astype("<f4")
    return sd

# ---------------------------------------------------------------- safetensors
def write_safetensors(path, tensors):
    hdr, blobs, off = {}, [], 0
    for name in sorted(tensors):                       # real safetensors sorts keys: bias < weight
        arr, dt = tensors[name]
        b = arr.tobytes()
        hdr[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b); off += len(b)
    hdr["__metadata__"] = {"format": "pt"}
    h = json.dumps(hdr, separators=(",", ":")).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    open(path, "wb").write(struct.pack("<Q", len(h)) + h + b"".join(blobs))

# ---------------------------------------------------------------- torch-style zip
def _fake_torch():
    torch = types.ModuleType("torch"); utils = types.ModuleType("torch._utils")
    def _rebuild_tensor_v2(*a): pass
    _rebuild_tensor_v2.__module__ = "torch._utils"; _rebuild_tensor_v2.__qualname__ = "_rebuild_tensor_v2"
    utils._rebuild_tensor_v2 = _rebuild_tensor_v2
    class FloatStorage: pass
    FloatStorage.__module__ = "torch"; FloatStorage.__qualname__ = "FloatStorage"
    torch.FloatStorage = FloatStorage; torch._utils = utils
    sys.modules["torch"] = torch; sys.modules["torch._utils"] = utils
    return _rebuild_tensor_v2, FloatStorage

class _Storage:  # placeholder that the pickler turns into a persistent id
    def __init__(self, key, n): self.key, self.n = key, n

def write_torch_zip(path, obj_builder):
    rebuild, FloatStorage = _fake_torch()
    from collections import OrderedDict
    storages = {}
    class T:  # tensor stand-in -> __reduce__ mirrors torch.Tensor._reduce_ex_
        def __init__(self, arr):
            self.arr = arr; self.key = str(len(storages)); storages[self.key] = arr.tobytes()
        def __reduce__(self):
            a = self.arr; stride = tuple(int(s // 4) for s in a.strides)
            return (rebuild, (_Storage(self.key, a.size), 0, tuple(a.shape), stride, False, OrderedDict()))
    class P(pickle.Pickler):
        def persistent_id(self, o):
            if isinstance(o, _Storage): return ("storage", FloatStorage, o.key, "cpu", o.n)
    buf = io.BytesIO(); P(buf, protocol=2).dump(obj_builder(T))
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        z.writestr("archive/data.pkl", buf.getvalue())
        z.writestr("archive/version", b"3\n")
        for k, b in storages.items(): z.writestr(f"archive/data/{k}", b)

def build_all():
    sd = conv_state()
    write_safetensors("test_conv.safetensors", {k: (v, "F32") for k, v in sd.items()})
    from collections import OrderedDict
    write_torch_zip("test_conv.pt", lambda T: OrderedDict((k, T(v)) for k, v in sd.items()))   # module order: weight, bias
    write_torch_zip("test_lightning.ckpt", lambda T: {
        "epoch": 3, "global_step": 120,
        "state_dict": OrderedDict(("model." + k, T(v)) for k, v in sd.items()),
        "optimizer_states": [{"state": {0: {"exp_avg": T(sd["layers.0.bias"])}}}]})
    f16 = rng.standard_normal((5, 7)).astype("<f2")
    bf = (rng.standard_normal((6,)).astype("<f4").view("<u4") >> 16).astype("<u2")
    write_safetensors("test_mixed.safetensors", {"a.weight": (f16, "F16"), "b.weight": (bf, "BF16"),
                                                 "ids": (np.arange(4, dtype="<i8"), "I64")})
    return sd

def self_check():
    """Re-implements the Rust offset + CRC maths and compares with zipfile's view."""
    for fn in ("test_conv.pt", "test_lightning.ckpt"):
        raw = bytearray(open(fn, "rb").read())
        z = zipfile.ZipFile(io.BytesIO(bytes(raw)))
        for zi in z.infolist():
            lo = zi.header_offset
            data_off = lo + 30 + struct.unpack_from("<H", raw, lo + 26)[0] + struct.unpack_from("<H", raw, lo + 28)[0]
            assert bytes(raw[data_off:data_off + zi.file_size]) == z.read(zi), (fn, zi.filename)
        zi = z.getinfo("archive/data/0"); lo = zi.header_offset
        data_off = lo + 30 + struct.unpack_from("<H", raw, lo + 26)[0] + struct.unpack_from("<H", raw, lo + 28)[0]
        raw[data_off:data_off + 4] = struct.pack("<f", 123.5)              # patch one weight
        crc = struct.pack("<I", zlib.crc32(bytes(raw[data_off:data_off + zi.file_size])))
        raw[lo + 14:lo + 18] = crc                                            # local header CRC
        cd = raw.rfind(b"PK\x01\x02")
        while cd != -1:                                                       # central directory CRC
            n = struct.unpack_from("<H", raw, cd + 28)[0]
            if raw[cd + 46:cd + 46 + n] == b"archive/data/0": raw[cd + 16:cd + 20] = crc
            cd = raw.rfind(b"PK\x01\x02", 0, cd)
        z2 = zipfile.ZipFile(io.BytesIO(bytes(raw)))
        assert z2.testzip() is None
        assert struct.unpack("<f", z2.read("archive/data/0")[:4])[0] == 123.5
        print("self-check ok:", fn)

if __name__ == "__main__":
    build_all()
    print("wrote test_conv.safetensors, test_conv.pt, test_lightning.ckpt, test_mixed.safetensors")
    if "--self-check" in sys.argv: self_check()
