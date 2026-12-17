"""Transliteration of receipt.rs (SHA-256 + JSON string escaping) checked against hashlib / json.
The round constants are parsed out of receipt.rs itself, so typos in the Rust file would show up here.
Validates the algorithm and constants, not the Rust compilation."""
import re, hashlib, json, os, random
src = open('receipt.rs').read()
K = [int(x, 16) for x in re.search(r"const K: \[u32; 64\] = \[(.*?)\];", src, re.S).group(1).replace('\n', ' ').replace(',', ' ').split()]
H0 = [int(x, 16) for x in re.search(r"const H0: \[u32; 8\] = \[(.*?)\];", src, re.S).group(1).replace(',', ' ').split()]
assert len(K) == 64 and len(H0) == 8
M = 0xffffffff
def rotr(x, n): return ((x >> n) | (x << (32 - n))) & M
def block(h, blk):
    w = [int.from_bytes(blk[4*t:4*t+4], 'big') for t in range(16)] + [0]*48
    for t in range(16, 64):
        s0 = rotr(w[t-15], 7) ^ rotr(w[t-15], 18) ^ (w[t-15] >> 3)
        s1 = rotr(w[t-2], 17) ^ rotr(w[t-2], 19) ^ (w[t-2] >> 10)
        w[t] = (w[t-16] + s0 + w[t-7] + s1) & M
    a, b, c, d, e, f, g, hh = h
    for t in range(64):
        s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)
        ch = (e & f) ^ (~e & M & g)
        t1 = (hh + s1 + ch + K[t] + w[t]) & M
        s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)
        maj = (a & b) ^ (a & c) ^ (b & c)
        t2 = (s0 + maj) & M
        hh, g, f, e, d, c, b, a = g, f, e, (d + t1) & M, c, b, a, (t1 + t2) & M
    return [(x + y) & M for x, y in zip(h, [a, b, c, d, e, f, g, hh])]
def sha256_hex(data):
    h = list(H0); full = len(data) // 64 * 64
    for i in range(0, full, 64): h = block(h, data[i:i+64])
    tail = bytearray(data[full:]); tail.append(0x80)
    while len(tail) % 64 != 56: tail.append(0)
    tail += ((len(data) * 8) & 0xffffffffffffffff).to_bytes(8, 'big')
    for i in range(0, len(tail), 64): h = block(h, bytes(tail[i:i+64]))
    return ''.join(f"{x:08x}" for x in h)
bad = 0
for n in list(range(0, 300)) + [1000, 4095, 4096, 65537, 1_000_003]:
    d = os.urandom(n)
    if sha256_hex(d) != hashlib.sha256(d).hexdigest(): bad += 1; print("MISMATCH at length", n)
for msg in [b"", b"abc", b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"]:
    assert sha256_hex(msg) == hashlib.sha256(msg).hexdigest()
print("sha256: 307 lengths + 3 NIST-style vectors,", "all match hashlib" if not bad else f"{bad} MISMATCHES")
# JSON escaper (mirror of jstr)
def jstr(s):
    o = ['"']
    for c in s:
        if c == '"': o.append('\\"')
        elif c == '\\': o.append('\\\\')
        elif c == '\n': o.append('\\n')
        elif c == '\r': o.append('\\r')
        elif c == '\t': o.append('\\t')
        elif ord(c) < 0x20: o.append('\\u%04x' % ord(c))
        else: o.append(c)
    o.append('"'); return ''.join(o)
tests = ['plain', 'say "hi"\r\n\tpath C:\\models\\x.bin', 'unicode × → ✓ 日本', '\x01\x1f', '']
for t in tests: assert json.loads(jstr(t)) == t
random.seed(1)
for _ in range(2000):
    t = ''.join(chr(random.choice([random.randint(0, 127), random.randint(128, 0x2fff)])) for _ in range(random.randint(0, 40)))
    assert json.loads(jstr(t)) == t
print("jstr: 2005 strings round-trip through a real JSON parser")
