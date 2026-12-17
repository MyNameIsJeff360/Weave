"""Python port of glob_expand / glob_match / norm_patterns / name_matches from main.rs,
exercised on Llama-style tensor names. Validates the pattern semantics, not the Rust build."""
def glob_expand(p):
    if '(' not in p: return [p]
    o = p.index('(')
    if ')' not in p[o:]: return [p]
    c = o + p[o:].index(')')
    pre, body, post = p[:o], p[o+1:c], p[c+1:]
    alts = []
    import re
    for part in re.split(r'[|,]', body):
        part = part.strip()
        if '..' in part:
            a, b = part.split('..', 1)
            try:
                a, b = int(a), int(b)
                if a <= b and b - a < 100000: alts += [str(k) for k in range(a, b+1)]
                continue
            except ValueError: pass
        alts.append(part)
    out = []
    for a in alts: out += glob_expand(pre + a + post)
    return out

def glob_match(p, t):
    i = j = 0; star = -1; mark = 0
    while j < len(t):
        if i < len(p) and (p[i] == '?' or p[i] == t[j]) and p[i] != '*': i += 1; j += 1
        elif i < len(p) and p[i] == '*': star = i; mark = j; i += 1
        elif star != -1: i = star + 1; mark += 1; j = mark
        else: return False
    while i < len(p) and p[i] == '*': i += 1
    return i == len(p)

def norm_patterns(pat):
    p = pat.strip()
    if '/' in p:
        segs = []
        for s in [x for x in p.split('/') if x]:
            rangeish = '..' in s and all(c.isdigit() or c in '.,-' for c in s)
            segs.append(f'({s})' if rangeish else s)
        p = '.'.join(segs)
    out = []
    for e in glob_expand(p):
        for alt in e.split('|'):
            if alt.strip(): out.append(alt.strip())
    return out

def name_matches(p, name):
    if glob_match(p, name): return True
    return any(c == '.' and glob_match(p, name[:i]) for i, c in enumerate(name))

names = []
for l in range(32):
    for m in ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]:
        names.append(f"model.layers.{l}.{m}.weight")
    names += [f"model.layers.{l}.input_layernorm.weight", f"model.layers.{l}.post_attention_layernorm.weight"]
names += ["model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"]
def hits(pat): 
    ps = norm_patterns(pat); return [n for n in names if any(name_matches(p, n) for p in ps)]
tests = [
  ("*.mlp.down_proj.weight", 32),
  ("/model/layers/0..31/self_attn/q_proj", 32),
  ("model/layers/0..3/self_attn/q_proj", 4),
  ("model.layers.(0..31).self_attn.q_proj", 32),
  ("model.layers.(0..1,5).self_attn.(q_proj|k_proj)", 6),
  ("*.self_attn.*", 128),
  ("*_proj.weight", 224),
  ("*layernorm*", 64),
  ("lm_head|model.embed_tokens", 2),
  ("model.layers.31", 9),
  ("nothing.here", 0),
  ("model.layers.3.self_attn.q_proj.weight", 1),
  ("model.layers.?.mlp.up_proj", 10),
]
bad = 0
for pat, want in tests:
    got = len(hits(pat)); ok = got == want; bad += not ok
    print(("ok  " if ok else "FAIL"), f"{pat!r:55} -> {got} (expected {want})")
print("all passed" if not bad else f"{bad} FAILED")
