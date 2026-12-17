//! Weave receipts: a small JSON record that makes an edit reproducible and checkable.
//!
//! A receipt stores the full script, the SHA-256 of every input file, and the SHA-256 and
//! size of the output file. `modelviewer --verify receipt.json` replays the script on the
//! original input(s) and checks that exactly the same bytes come out. Std only.

#![allow(dead_code)]

// ---------------------------------------------------------------- SHA-256 (FIPS 180-4)

const H0: [u32; 8] = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];

fn sha256_block(h: &mut [u32; 8], block: &[u8]) {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut w = [0u32; 64];
    for t in 0..16 {
        w[t] = u32::from_be_bytes([block[4 * t], block[4 * t + 1], block[4 * t + 2], block[4 * t + 3]]);
    }
    for t in 16..64 {
        let s0 = w[t - 15].rotate_right(7) ^ w[t - 15].rotate_right(18) ^ (w[t - 15] >> 3);
        let s1 = w[t - 2].rotate_right(17) ^ w[t - 2].rotate_right(19) ^ (w[t - 2] >> 10);
        w[t] = w[t - 16].wrapping_add(s0).wrapping_add(w[t - 7]).wrapping_add(s1);
    }
    let mut a = h[0];
    let mut b = h[1];
    let mut c = h[2];
    let mut d = h[3];
    let mut e = h[4];
    let mut f = h[5];
    let mut g = h[6];
    let mut hh = h[7];
    for t in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ (!e & g);
        let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[t]).wrapping_add(w[t]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = s0.wrapping_add(maj);
        hh = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
    }
    h[0] = h[0].wrapping_add(a);
    h[1] = h[1].wrapping_add(b);
    h[2] = h[2].wrapping_add(c);
    h[3] = h[3].wrapping_add(d);
    h[4] = h[4].wrapping_add(e);
    h[5] = h[5].wrapping_add(f);
    h[6] = h[6].wrapping_add(g);
    h[7] = h[7].wrapping_add(hh);
}

/// Lower-case hex SHA-256 of `data`. Streams the full 64-byte blocks straight from the slice
/// (no copy of the input) and only builds the padded tail separately.
pub fn sha256_hex(data: &[u8]) -> String {
    let mut h = H0;
    let full = data.len() / 64 * 64;
    for chunk in data[..full].chunks_exact(64) {
        sha256_block(&mut h, chunk);
    }
    let mut tail: Vec<u8> = data[full..].to_vec();
    tail.push(0x80);
    while tail.len() % 64 != 56 {
        tail.push(0);
    }
    tail.extend_from_slice(&((data.len() as u64).wrapping_mul(8)).to_be_bytes());
    for chunk in tail.chunks_exact(64) {
        sha256_block(&mut h, chunk);
    }
    let mut s = String::with_capacity(64);
    for x in h.iter() {
        s.push_str(&format!("{:08x}", x));
    }
    s
}

// ---------------------------------------------------------------- JSON writing

pub fn jstr(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

/// Per-tensor change summary: how many values differ from the loaded file and how big the change is.
pub struct Change {
    pub name: String,
    pub changed: usize,
    pub of: usize,
    pub rms_delta: f64, // root-mean-square of (new - old) over the changed values
}

pub struct ReceiptData {
    pub script: String,
    /// (role, path, sha256) - role is "model" for --model, "import" for `import "..."`
    pub inputs: Vec<(String, String, String)>,
    pub out_path: String,
    pub out_sha: String,
    pub out_format: String,
    pub out_bytes: usize,
    pub total_changed: usize,
    pub total_values: usize,
    pub tensors: Vec<Change>,
}

pub fn platform() -> String {
    format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH)
}

pub fn to_json(r: &ReceiptData) -> String {
    const MAX_LISTED: usize = 500;
    let mut s = String::new();
    s.push_str("{\n");
    s.push_str("  \"weave_receipt\": 1,\n");
    s.push_str(&format!("  \"tool\": {},\n", jstr(&format!("modelviewer {}", option_env!("CARGO_PKG_VERSION").unwrap_or("unknown")))));
    s.push_str(&format!("  \"platform\": {},\n", jstr(&platform())));
    s.push_str(&format!("  \"script_sha256\": {},\n", jstr(&sha256_hex(r.script.as_bytes()))));
    s.push_str(&format!("  \"script\": {},\n", jstr(&r.script)));
    s.push_str("  \"inputs\": [\n");
    for (k, (role, path, sha)) in r.inputs.iter().enumerate() {
        s.push_str(&format!("    {{\"role\": {}, \"path\": {}, \"sha256\": {}}}{}\n", jstr(role), jstr(path), jstr(sha), if k + 1 < r.inputs.len() { "," } else { "" }));
    }
    s.push_str("  ],\n");
    s.push_str(&format!("  \"output\": {{\"path\": {}, \"sha256\": {}, \"format\": {}, \"bytes\": {}}},\n", jstr(&r.out_path), jstr(&r.out_sha), jstr(&r.out_format), r.out_bytes));
    s.push_str(&format!("  \"values_changed\": {},\n", r.total_changed));
    s.push_str(&format!("  \"values_total\": {},\n", r.total_values));
    s.push_str(&format!("  \"tensors_truncated\": {},\n", r.tensors.len() > MAX_LISTED));
    s.push_str("  \"tensors_changed\": [\n");
    let shown = r.tensors.len().min(MAX_LISTED);
    for (k, c) in r.tensors.iter().take(shown).enumerate() {
        s.push_str(&format!("    {{\"name\": {}, \"changed\": {}, \"of\": {}, \"rms_delta\": {:e}}}{}\n", jstr(&c.name), c.changed, c.of, if c.rms_delta.is_finite() { c.rms_delta } else { 0.0 }, if k + 1 < shown { "," } else { "" }));
    }
    s.push_str("  ],\n");
    s.push_str("  \"note\": \"Replay is bit-exact on the same platform and build. Scripts that call exp, log, sin, cos, tanh or pow can differ in the last bit between platforms; use --tolerance when verifying across machines.\"\n");
    s.push_str("}\n");
    s
}
