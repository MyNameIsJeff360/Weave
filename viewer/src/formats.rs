//! Multi-format checkpoint support for the Weave model viewer (std only, no extra crates).
//!
//! Supported containers (detected by CONTENT, not by file extension):
//!   * safetensors            - 8-byte LE header length, JSON header, raw tensor bytes
//!   * PyTorch zip checkpoint - `.pt` / `.pth` / `.ckpt` written by torch.save (zip + pickle);
//!                              also PyTorch-Lightning `.ckpt` (the `state_dict` is picked out)
//!
//! Design: edits are written back by PATCHING the original file bytes in place. Only
//! elements whose value actually changed are re-encoded; everything else (non-float
//! tensors, metadata, optimizer state, pickled hyper-parameters, untouched weights) is
//! preserved bit-for-bit. Shapes and sizes never change, so no re-serialisation is needed.

#![allow(dead_code)]

use std::collections::HashMap;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum DType { F32, F16, BF16, F64 }

impl DType {
    pub fn size(self) -> usize { match self { DType::F32 => 4, DType::F16 | DType::BF16 => 2, DType::F64 => 8 } }
    pub fn label(self) -> &'static str { match self { DType::F32 => "F32", DType::F16 => "F16", DType::BF16 => "BF16", DType::F64 => "F64" } }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind { Safetensors, Torch }

impl Kind {
    pub fn label(self) -> &'static str { match self { Kind::Safetensors => "safetensors", Kind::Torch => "PyTorch" } }
    pub fn ext(self) -> &'static str { match self { Kind::Safetensors => "safetensors", Kind::Torch => "pt" } }
}

/// One float tensor that lives inside the container's byte buffer.
#[derive(Clone, Debug)]
pub struct Slot {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub offset: usize, // absolute byte offset into `Container::bytes`
    pub count: usize,  // number of elements
    pub zip_entry: Option<usize>, // torch only: index into `Container::entries`
}

/// A zip entry (torch only) - needed to refresh CRCs after patching.
#[derive(Clone, Debug)]
struct Entry { data_off: usize, size: usize, crc_local: usize, crc_central: usize, desc_crc: Option<usize> }

pub struct Container {
    pub kind: Kind,
    pub bytes: Vec<u8>,
    pub slots: Vec<Slot>,       // in the order they are laid out in the flat f32 stream
    pub skipped: Vec<String>,   // tensors we left untouched (non-float, strided, aliases ...)
    entries: Vec<Entry>,
}

// ------------------------------------------------------------------ detection

/// Returns `Some(kind)` if the bytes look like one of the foreign containers.
pub fn sniff(b: &[u8]) -> Option<Kind> {
    if b.len() >= 4 && &b[0..4] == b"PK\x03\x04" { return Some(Kind::Torch); }
    if b.len() >= 10 {
        let n = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
        if n >= 2 && n <= (b.len() as u64) - 8 && b[8] == b'{' { return Some(Kind::Safetensors); } // <= : a file with a header and no tensors ends exactly at the header
    }
    // legacy (pre-1.6) torch.save: protocol-2 pickle that starts with torch's magic-number LONG
    if b.len() >= 14 && b[0..4] == [0x80, 0x02, 0x8a, 0x0a] && b[4..14] == [0x6c, 0xfc, 0x9c, 0x46, 0xf9, 0x20, 0x6a, 0xa8, 0x50, 0x19] { return Some(Kind::Torch); }
    None
}

pub fn load(b: Vec<u8>) -> Result<Option<Container>, String> {
    match sniff(&b) {
        Some(Kind::Safetensors) => load_safetensors(b).map(Some),
        Some(Kind::Torch) => load_torch(b).map(Some),
        None => Ok(None),
    }
}

// ------------------------------------------------------------------ element codec

fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 { s << 31 } else {
            // subnormal: normalise
            let mut e2: i32 = 127 - 15 + 1;
            let mut m2 = m;
            while m2 & 0x400 == 0 { m2 <<= 1; e2 -= 1; }
            (s << 31) | ((e2 as u32) << 23) | ((m2 & 0x3ff) << 13)
        }
    } else if e == 0x1f {
        (s << 31) | 0x7f80_0000 | (m << 13)
    } else {
        (s << 31) | ((e + 127 - 15) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

fn f32_to_f16(f: f32) -> u16 {
    let x = f.to_bits();
    let s = ((x >> 16) & 0x8000) as u16;
    let e = ((x >> 23) & 0xff) as i32;
    let m = x & 0x7f_ffff;
    if e == 0xff { return s | 0x7c00 | if m != 0 { 0x200 } else { 0 }; }
    let ne = e - 127 + 15;
    if ne >= 0x1f { return s | 0x7c00; }               // overflow -> inf
    if ne <= 0 {
        if ne < -10 { return s; }                       // underflow -> 0
        let mm = m | 0x80_0000;
        let shift = (14 - ne) as u32;
        let mut r = (mm >> shift) as u16;
        let rem = mm & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        if rem > half || (rem == half && (r & 1) == 1) { r += 1; }
        return s | r;
    }
    let mut r = s | ((ne as u16) << 10) | ((m >> 13) as u16);
    let rem = m & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (r & 1) == 1) { r += 1; } // may carry into exponent: correct
    r
}

fn bf16_to_f32(h: u16) -> f32 { f32::from_bits((h as u32) << 16) }

fn f32_to_bf16(f: f32) -> u16 {
    let x = f.to_bits();
    if f.is_nan() { return ((x >> 16) as u16) | 0x40; }
    let lsb = (x >> 16) & 1;
    ((x.wrapping_add(0x7fff + lsb)) >> 16) as u16
}

fn read_elem(dt: DType, b: &[u8]) -> f32 {
    match dt {
        DType::F32 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        DType::F16 => f16_to_f32(u16::from_le_bytes([b[0], b[1]])),
        DType::BF16 => bf16_to_f32(u16::from_le_bytes([b[0], b[1]])),
        DType::F64 => f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f32,
    }
}

fn write_elem(dt: DType, v: f32, out: &mut [u8]) {
    match dt {
        DType::F32 => out[..4].copy_from_slice(&v.to_le_bytes()),
        DType::F16 => out[..2].copy_from_slice(&f32_to_f16(v).to_le_bytes()),
        DType::BF16 => out[..2].copy_from_slice(&f32_to_bf16(v).to_le_bytes()),
        DType::F64 => out[..8].copy_from_slice(&(v as f64).to_le_bytes()),
    }
}

// ------------------------------------------------------------------ public API on Container

impl Container {
    /// Total number of f32 values in the flat stream.
    pub fn total(&self) -> usize { self.slots.iter().map(|s| s.count).sum() }

    /// Decode every float tensor, in slot order, into one flat f32 vector.
    pub fn flatten(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.total());
        for s in &self.slots {
            let sz = s.dtype.size();
            for k in 0..s.count {
                let o = s.offset + k * sz;
                out.push(read_elem(s.dtype, &self.bytes[o..o + sz]));
            }
        }
        out
    }

    /// Produce the file bytes with `flat` patched in. `flat` may be longer than `total()`
    /// (padding added by the viewer); the extra values are ignored. Only elements whose
    /// value differs from what is currently in the file are rewritten.
    pub fn to_bytes(&self, flat: &[f32]) -> Result<Vec<u8>, String> {
        if flat.len() < self.total() {
            return Err(format!("edited data has {} values but the file has {}", flat.len(), self.total()));
        }
        let mut b = self.bytes.clone();
        let mut pos = 0usize;
        let mut dirty: Vec<usize> = vec![];
        for s in &self.slots {
            let sz = s.dtype.size();
            let mut touched = false;
            for k in 0..s.count {
                let o = s.offset + k * sz;
                let old = read_elem(s.dtype, &b[o..o + sz]);
                let new = flat[pos + k];
                if old.to_bits() != new.to_bits() && !(old.is_nan() && new.is_nan()) {
                    write_elem(s.dtype, new, &mut b[o..o + sz]);
                    touched = true;
                }
            }
            if touched { if let Some(e) = s.zip_entry { if !dirty.contains(&e) { dirty.push(e); } } }
            pos += s.count;
        }
        // zip: refresh CRC-32 of every storage entry we touched
        for e in dirty {
            let en = &self.entries[e];
            let crc = crc32(&b[en.data_off..en.data_off + en.size]).to_le_bytes();
            b[en.crc_local..en.crc_local + 4].copy_from_slice(&crc);
            b[en.crc_central..en.crc_central + 4].copy_from_slice(&crc);
            if let Some(d) = en.desc_crc { b[d..d + 4].copy_from_slice(&crc); }
        }
        Ok(b)
    }

    /// Human-readable tensor listing (used by `--info` and the loader log).
    pub fn describe(&self) -> String {
        let mut s = format!("{} file, {} float tensors, {} values\n", self.kind.label(), self.slots.len(), self.total());
        for t in &self.slots {
            let shape: Vec<String> = t.shape.iter().map(|d| d.to_string()).collect();
            s += &format!("  {:<56} {:<5} [{}]\n", t.name, t.dtype.label(), shape.join(", "));
        }
        for n in &self.skipped { s += &format!("  (left untouched) {n}\n"); }
        s
    }
}

// ------------------------------------------------------------------ ordering

/// Split a name into text / number chunks so that `layers.2` sorts before `layers.10`.
fn natural_key(s: &str) -> Vec<(u8, String, u64)> {
    let mut out = vec![];
    let cs: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < cs.len() {
        if cs[i].is_ascii_digit() {
            let mut j = i;
            while j < cs.len() && cs[j].is_ascii_digit() { j += 1; }
            let t: String = cs[i..j].iter().collect();
            out.push((0, String::new(), t.parse::<u64>().unwrap_or(0)));
            i = j;
        } else {
            let mut j = i;
            while j < cs.len() && !cs[j].is_ascii_digit() { j += 1; }
            out.push((1, cs[i..j].iter().collect(), 0));
            i = j;
        }
    }
    out
}

/// safetensors stores keys alphabetically (`x.bias` before `x.weight`). The viewer wants
/// each layer as weights THEN biases, so sort naturally with weight < bias per module.
fn layer_order(slots: &mut Vec<Slot>) {
    fn split(n: &str) -> (String, u8, String) {
        match n.rfind('.') {
            Some(p) => {
                let leaf = &n[p + 1..];
                let rank = if leaf == "weight" || leaf == "kernel" { 0 } else if leaf == "bias" { 1 } else { 2 };
                (n[..p].to_string(), rank, leaf.to_string())
            }
            None => (n.to_string(), 2, String::new()),
        }
    }
    slots.sort_by(|a, b| {
        let (pa, ra, la) = split(&a.name);
        let (pb, rb, lb) = split(&b.name);
        natural_key(&pa).cmp(&natural_key(&pb)).then(ra.cmp(&rb)).then(la.cmp(&lb))
    });
}

// ------------------------------------------------------------------ tiny JSON (safetensors header)

#[derive(Clone, Debug)]
pub enum Json { Null, Bool(bool), Num(f64), Str(String), Arr(Vec<Json>), Obj(Vec<(String, Json)>) }

impl Json {
    pub fn get(&self, k: &str) -> Option<&Json> {
        if let Json::Obj(v) = self { v.iter().find(|(n, _)| n == k).map(|(_, x)| x) } else { None }
    }
    pub fn as_str(&self) -> Option<&str> { if let Json::Str(s) = self { Some(s.as_str()) } else { None } }
    pub fn as_f64(&self) -> Option<f64> { if let Json::Num(x) = self { Some(*x) } else { None } }
    pub fn as_arr(&self) -> Option<&Vec<Json>> { if let Json::Arr(a) = self { Some(a) } else { None } }
}

/// Parse a JSON document (used to read Weave receipts).
pub fn parse_json(text: &str) -> Result<Json, String> {
    let mut p = JP { s: text.as_bytes(), i: 0 };
    p.val()
}

struct JP<'a> { s: &'a [u8], i: usize }

impl<'a> JP<'a> {
    fn ws(&mut self) { while self.i < self.s.len() && (self.s[self.i] as char).is_ascii_whitespace() { self.i += 1; } }
    fn eat(&mut self, c: u8) -> Result<(), String> {
        self.ws();
        if self.i < self.s.len() && self.s[self.i] == c { self.i += 1; Ok(()) } else { Err(format!("json: expected '{}' at byte {}", c as char, self.i)) }
    }
    fn val(&mut self) -> Result<Json, String> {
        self.ws();
        if self.i >= self.s.len() { return Err("json: unexpected end".into()); }
        match self.s[self.i] {
            b'{' => {
                self.i += 1;
                let mut v = vec![];
                self.ws();
                if self.i < self.s.len() && self.s[self.i] == b'}' { self.i += 1; return Ok(Json::Obj(v)); }
                loop {
                    self.ws();
                    let k = self.string()?;
                    self.eat(b':')?;
                    let x = self.val()?;
                    v.push((k, x));
                    self.ws();
                    if self.i < self.s.len() && self.s[self.i] == b',' { self.i += 1; continue; }
                    self.eat(b'}')?;
                    return Ok(Json::Obj(v));
                }
            }
            b'[' => {
                self.i += 1;
                let mut v = vec![];
                self.ws();
                if self.i < self.s.len() && self.s[self.i] == b']' { self.i += 1; return Ok(Json::Arr(v)); }
                loop {
                    v.push(self.val()?);
                    self.ws();
                    if self.i < self.s.len() && self.s[self.i] == b',' { self.i += 1; continue; }
                    self.eat(b']')?;
                    return Ok(Json::Arr(v));
                }
            }
            b'"' => Ok(Json::Str(self.string()?)),
            b't' => { self.i += 4; Ok(Json::Bool(true)) }
            b'f' => { self.i += 5; Ok(Json::Bool(false)) }
            b'n' => { self.i += 4; Ok(Json::Null) }
            _ => {
                let st = self.i;
                while self.i < self.s.len() && matches!(self.s[self.i], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E') { self.i += 1; }
                let t = std::str::from_utf8(&self.s[st..self.i]).map_err(|_| "json: bad number")?;
                t.parse::<f64>().map(Json::Num).map_err(|_| format!("json: bad number '{t}'"))
            }
        }
    }
    fn string(&mut self) -> Result<String, String> {
        self.eat(b'"')?;
        let mut out: Vec<u8> = vec![];
        while self.i < self.s.len() {
            let c = self.s[self.i];
            self.i += 1;
            match c {
                b'"' => return String::from_utf8(out).map_err(|_| "json: invalid utf-8".to_string()),
                b'\\' => {
                    let e = *self.s.get(self.i).ok_or("json: bad escape")?;
                    self.i += 1;
                    match e {
                        b'n' => out.push(b'\n'), b't' => out.push(b'\t'), b'r' => out.push(b'\r'),
                        b'b' => out.push(8), b'f' => out.push(12),
                        b'u' => {
                            let h = std::str::from_utf8(self.s.get(self.i..self.i + 4).ok_or("json: bad \\u")?).map_err(|_| "json: bad \\u")?;
                            let cp = u32::from_str_radix(h, 16).map_err(|_| "json: bad \\u")?;
                            self.i += 4;
                            let ch = char::from_u32(cp).unwrap_or('\u{fffd}');
                            let mut buf = [0u8; 4];
                            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                        other => out.push(other), // " \ /
                    }
                }
                _ => out.push(c),
            }
        }
        Err("json: unterminated string".into())
    }
}

// ------------------------------------------------------------------ safetensors

fn load_safetensors(b: Vec<u8>) -> Result<Container, String> {
    let n = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as usize;
    let hdr_end = 8usize.checked_add(n).filter(|&e| e <= b.len()).ok_or("safetensors: header length exceeds file size")?;
    let mut p = JP { s: &b[8..hdr_end], i: 0 };
    let root = p.val().map_err(|e| format!("safetensors header: {e}"))?;
    let Json::Obj(items) = root else { return Err("safetensors header is not a JSON object".into()) };
    let data_start = hdr_end;
    let mut slots: Vec<Slot> = vec![];
    let mut skipped: Vec<String> = vec![];
    for (name, v) in items {
        if name == "__metadata__" { continue; }
        let Json::Obj(f) = v else { continue };
        let mut dtype = String::new();
        let mut shape: Vec<usize> = vec![];
        let mut offs: Vec<usize> = vec![];
        for (k, x) in f {
            match (k.as_str(), x) {
                ("dtype", Json::Str(s)) => dtype = s,
                ("shape", Json::Arr(a)) => shape = a.iter().map(|d| if let Json::Num(x) = d { *x as usize } else { 0 }).collect(),
                ("data_offsets", Json::Arr(a)) => offs = a.iter().map(|d| if let Json::Num(x) = d { *x as usize } else { 0 }).collect(),
                _ => {}
            }
        }
        if offs.len() != 2 || offs[1] < offs[0] { return Err(format!("safetensors: bad data_offsets for '{name}'")); }
        let dt = match dtype.as_str() { "F32" => DType::F32, "F16" => DType::F16, "BF16" => DType::BF16, "F64" => DType::F64, _ => {
            skipped.push(format!("{name} ({dtype}, not a float type we edit)"));
            continue;
        } };
        let count: usize = shape.iter().product();
        if count * dt.size() != offs[1] - offs[0] { return Err(format!("safetensors: '{name}' shape/offsets disagree")); }
        let off = data_start + offs[0];
        if off + count * dt.size() > b.len() { return Err(format!("safetensors: '{name}' runs past end of file (truncated?)")); }
        slots.push(Slot { name, dtype: dt, shape, offset: off, count, zip_entry: None });
    }
    if slots.is_empty() { return Err("safetensors file contains no float tensors".into()); }
    layer_order(&mut slots);
    Ok(Container { kind: Kind::Safetensors, bytes: b, slots, skipped, entries: vec![] })
}

// ------------------------------------------------------------------ CRC-32

fn crc32(d: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for i in 0..256u32 {
        let mut c = i;
        for _ in 0..8 { c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 }; }
        table[i as usize] = c;
    }
    let mut c = 0xFFFF_FFFFu32;
    for &x in d { c = table[((c ^ x as u32) & 0xff) as usize] ^ (c >> 8); }
    c ^ 0xFFFF_FFFF
}

// ------------------------------------------------------------------ zip

struct ZipFile { name: String, entry: Entry }

fn u16at(b: &[u8], o: usize) -> Result<usize, String> { b.get(o..o + 2).map(|x| u16::from_le_bytes([x[0], x[1]]) as usize).ok_or_else(|| "zip: truncated".to_string()) }
fn u32at(b: &[u8], o: usize) -> Result<usize, String> { b.get(o..o + 4).map(|x| u32::from_le_bytes([x[0], x[1], x[2], x[3]]) as usize).ok_or_else(|| "zip: truncated".to_string()) }
fn u64at(b: &[u8], o: usize) -> Result<usize, String> { b.get(o..o + 8).map(|x| u64::from_le_bytes([x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]]) as usize).ok_or_else(|| "zip: truncated".to_string()) }

fn read_zip(b: &[u8]) -> Result<Vec<ZipFile>, String> {
    // locate end-of-central-directory record
    if b.len() < 22 { return Err("zip: file too small".into()); }
    let lo = b.len().saturating_sub(22 + 65535);
    let mut eocd = None;
    let mut i = b.len() - 22;
    loop {
        if &b[i..i + 4] == b"PK\x05\x06" { eocd = Some(i); break; }
        if i == lo { break; }
        i -= 1;
    }
    let eocd = eocd.ok_or("zip: end-of-central-directory not found (corrupt file?)")?;
    let mut count = u16at(b, eocd + 10)?;
    let mut cd_off = u32at(b, eocd + 16)?;
    if (count == 0xffff || cd_off == 0xffff_ffff) && eocd >= 20 && &b[eocd - 20..eocd - 16] == b"PK\x06\x07" {
        let z64 = u64at(b, eocd - 20 + 8)?;
        if b.get(z64..z64 + 4) != Some(&b"PK\x06\x06"[..]) { return Err("zip64: bad end record".into()); }
        count = u64at(b, z64 + 32)?;
        cd_off = u64at(b, z64 + 48)?;
    }
    let mut out = vec![];
    let mut p = cd_off;
    for _ in 0..count {
        if b.get(p..p + 4) != Some(&b"PK\x01\x02"[..]) { return Err("zip: bad central directory".into()); }
        let flags = u16at(b, p + 8)?;
        let method = u16at(b, p + 10)?;
        let mut csize = u32at(b, p + 20)?;
        let mut usize_ = u32at(b, p + 24)?;
        let nlen = u16at(b, p + 28)?;
        let elen = u16at(b, p + 30)?;
        let clen = u16at(b, p + 32)?;
        let mut lho = u32at(b, p + 42)?;
        let name = String::from_utf8_lossy(b.get(p + 46..p + 46 + nlen).ok_or("zip: truncated")?).into_owned();
        // zip64 extra field (id 0x0001): holds, in order, whichever of usize/csize/offset were 0xFFFFFFFF
        let mut e = p + 46 + nlen;
        let eend = e + elen;
        while e + 4 <= eend {
            let id = u16at(b, e)?;
            let len = u16at(b, e + 2)?;
            if id == 1 {
                let mut q = e + 4;
                if usize_ == 0xffff_ffff { usize_ = u64at(b, q)?; q += 8; }
                if csize == 0xffff_ffff { csize = u64at(b, q)?; q += 8; }
                if lho == 0xffff_ffff { lho = u64at(b, q)?; }
            }
            e += 4 + len;
        }
        if !name.ends_with('/') {
            if method != 0 { return Err(format!("zip entry '{name}' is compressed (method {method}); torch checkpoints are stored uncompressed - was this file re-zipped?")); }
            if b.get(lho..lho + 4) != Some(&b"PK\x03\x04"[..]) { return Err("zip: bad local header".into()); }
            let lname = u16at(b, lho + 26)?;
            let lextra = u16at(b, lho + 28)?;
            let data_off = lho + 30 + lname + lextra;
            if data_off + usize_ > b.len() { return Err(format!("zip entry '{name}' runs past end of file (truncated?)")); }
            let desc_crc = if flags & 8 != 0 {
                let d = data_off + usize_;
                if b.get(d..d + 4) == Some(&b"PK\x07\x08"[..]) { Some(d + 4) } else { Some(d) }
            } else { None };
            out.push(ZipFile { name, entry: Entry { data_off, size: usize_, crc_local: lho + 14, crc_central: p + 16, desc_crc } });
        }
        p += 46 + nlen + elen + clen;
    }
    Ok(out)
}

// ------------------------------------------------------------------ minimal pickle VM

#[derive(Clone, Debug)]
enum V {
    None, Bool(bool), Int(i64), Float(f64), Str(String), Bytes,
    Tuple(Vec<V>), List(Vec<V>), Dict(Vec<(V, V)>),
    Global(String),                                       // module.name
    Storage { key: String, dtype: Option<DType>, },       // from persistent id
    Tensor { key: String, dtype: Option<DType>, offset: usize, size: Vec<usize>, stride: Vec<usize> },
    Obj,                                                  // any python object we do not care about
}

fn dtype_of_storage_name(n: &str) -> Option<DType> {
    match n {
        "FloatStorage" | "float32" => Some(DType::F32),
        "HalfStorage" | "float16" => Some(DType::F16),
        "BFloat16Storage" | "bfloat16" => Some(DType::BF16),
        "DoubleStorage" | "float64" => Some(DType::F64),
        _ => None,
    }
}

fn as_usize(v: &V) -> usize { match v { V::Int(i) if *i >= 0 => *i as usize, _ => 0 } }
fn as_usizes(v: &V) -> Vec<usize> { match v { V::Tuple(t) | V::List(t) => t.iter().map(as_usize).collect(), _ => vec![] } }

fn pickle_run(d: &[u8]) -> Result<V, String> {
    let mut st: Vec<V> = vec![];
    let mut marks: Vec<usize> = vec![];
    let mut memo: HashMap<u32, V> = HashMap::new();
    let mut memo_n: u32 = 0;
    let mut i = 0usize;
    macro_rules! need { ($n:expr) => { if i + $n > d.len() { return Err("pickle: truncated".into()); } } }
    macro_rules! pop { () => { st.pop().ok_or("pickle: stack underflow")? } }
    loop {
        need!(1);
        let op = d[i];
        i += 1;
        match op {
            0x80 => { need!(1); i += 1; }                                   // PROTO
            0x95 => { need!(8); i += 8; }                                   // FRAME
            b'.' => return st.pop().ok_or_else(|| "pickle: empty".to_string()),
            b'N' => st.push(V::None),
            0x88 => st.push(V::Bool(true)),
            0x89 => st.push(V::Bool(false)),
            b'(' => marks.push(st.len()),
            b'0' => { pop!(); }
            b'1' => { let m = marks.pop().ok_or("pickle: no mark")?; st.truncate(m); }
            b'2' => { let t = st.last().cloned().ok_or("pickle: underflow")?; st.push(t); }
            b'J' => { need!(4); st.push(V::Int(i32::from_le_bytes([d[i], d[i + 1], d[i + 2], d[i + 3]]) as i64)); i += 4; }
            b'K' => { need!(1); st.push(V::Int(d[i] as i64)); i += 1; }
            b'M' => { need!(2); st.push(V::Int(u16::from_le_bytes([d[i], d[i + 1]]) as i64)); i += 2; }
            0x8a => {                                                       // LONG1
                need!(1);
                let n = d[i] as usize; i += 1; need!(n);
                let mut v: i64 = 0;
                for k in (0..n.min(8)).rev() { v = (v << 8) | d[i + k] as i64; }
                if n > 0 && n < 8 && d[i + n - 1] & 0x80 != 0 { v -= 1i64 << (8 * n); }
                i += n;
                st.push(V::Int(v));
            }
            b'G' => { need!(8); st.push(V::Float(f64::from_be_bytes([d[i], d[i + 1], d[i + 2], d[i + 3], d[i + 4], d[i + 5], d[i + 6], d[i + 7]]))); i += 8; }
            b'X' | 0x8c | b'T' | b'U' | b'B' | b'C' => {
                let n = if op == b'X' || op == b'T' || op == b'B' { need!(4); let n = u32::from_le_bytes([d[i], d[i + 1], d[i + 2], d[i + 3]]) as usize; i += 4; n }
                        else { need!(1); let n = d[i] as usize; i += 1; n };
                need!(n);
                if op == b'B' || op == b'C' { st.push(V::Bytes); }
                else { st.push(V::Str(String::from_utf8_lossy(&d[i..i + n]).into_owned())); }
                i += n;
            }
            b'c' => {                                                       // GLOBAL module\nname\n
                let rd = |i: &mut usize| -> Result<String, String> {
                    let s = *i;
                    while *i < d.len() && d[*i] != b'\n' { *i += 1; }
                    if *i >= d.len() { return Err("pickle: truncated global".into()); }
                    let r = String::from_utf8_lossy(&d[s..*i]).into_owned();
                    *i += 1;
                    Ok(r)
                };
                let m = rd(&mut i)?; let n = rd(&mut i)?;
                st.push(V::Global(format!("{m}.{n}")));
            }
            0x93 => {                                                       // STACK_GLOBAL
                let n = pop!(); let m = pop!();
                let (V::Str(n), V::Str(m)) = (n, m) else { return Err("pickle: bad STACK_GLOBAL".into()) };
                st.push(V::Global(format!("{m}.{n}")));
            }
            b'q' => { need!(1); memo.insert(d[i] as u32, st.last().cloned().ok_or("pickle: underflow")?); i += 1; }
            b'r' => { need!(4); let k = u32::from_le_bytes([d[i], d[i + 1], d[i + 2], d[i + 3]]); memo.insert(k, st.last().cloned().ok_or("pickle: underflow")?); i += 4; }
            0x94 => { memo.insert(memo_n, st.last().cloned().ok_or("pickle: underflow")?); memo_n += 1; }
            b'h' => { need!(1); st.push(memo.get(&(d[i] as u32)).cloned().ok_or("pickle: bad memo ref")?); i += 1; }
            b'j' => { need!(4); let k = u32::from_le_bytes([d[i], d[i + 1], d[i + 2], d[i + 3]]); st.push(memo.get(&k).cloned().ok_or("pickle: bad memo ref")?); i += 4; }
            b')' => st.push(V::Tuple(vec![])),
            b']' => st.push(V::List(vec![])),
            b'}' => st.push(V::Dict(vec![])),
            0x8f => st.push(V::List(vec![])),                               // EMPTY_SET
            b't' => { let m = marks.pop().ok_or("pickle: no mark")?; let t = st.split_off(m); st.push(V::Tuple(t)); }
            0x85 => { let a = pop!(); st.push(V::Tuple(vec![a])); }
            0x86 => { let b = pop!(); let a = pop!(); st.push(V::Tuple(vec![a, b])); }
            0x87 => { let c = pop!(); let b = pop!(); let a = pop!(); st.push(V::Tuple(vec![a, b, c])); }
            b'l' => { let m = marks.pop().ok_or("pickle: no mark")?; let t = st.split_off(m); st.push(V::List(t)); }
            b'a' => { let x = pop!(); if let Some(V::List(l)) = st.last_mut() { l.push(x); } }
            b'e' | 0x90 => {                                                // APPENDS / ADDITEMS
                let m = marks.pop().ok_or("pickle: no mark")?; let t = st.split_off(m);
                if let Some(V::List(l)) = st.last_mut() { l.extend(t); }
            }
            b's' => { let v = pop!(); let k = pop!(); if let Some(V::Dict(dd)) = st.last_mut() { dd.push((k, v)); } }
            b'u' => {
                let m = marks.pop().ok_or("pickle: no mark")?; let t = st.split_off(m);
                if let Some(V::Dict(dd)) = st.last_mut() {
                    let mut it = t.into_iter();
                    while let (Some(k), Some(v)) = (it.next(), it.next()) { dd.push((k, v)); }
                }
            }
            b'd' => { let m = marks.pop().ok_or("pickle: no mark")?; let t = st.split_off(m); let mut dd = vec![]; let mut it = t.into_iter(); while let (Some(k), Some(v)) = (it.next(), it.next()) { dd.push((k, v)); } st.push(V::Dict(dd)); }
            b'Q' => {                                                       // BINPERSID: ('storage', type, key, location, numel)
                let pid = pop!();
                if let V::Tuple(t) = &pid {
                    if t.len() >= 3 {
                        let dtype = match &t[1] { V::Global(g) => dtype_of_storage_name(g.rsplit('.').next().unwrap_or("")), _ => None };
                        let key = match &t[2] { V::Str(s) => s.clone(), V::Int(n) => n.to_string(), _ => String::new() };
                        st.push(V::Storage { key, dtype });
                        continue;
                    }
                }
                st.push(V::Obj);
            }
            b'R' | 0x81 => {                                                // REDUCE / NEWOBJ
                let args = pop!(); let f = pop!();
                let a = if let V::Tuple(a) = args { a } else { vec![] };
                st.push(call(&f, a));
            }
            b'b' => { pop!(); }                                             // BUILD: state is irrelevant to us
            other => return Err(format!("pickle: unsupported opcode 0x{other:02x} (this checkpoint contains data the viewer can't parse)")),
        }
    }
}

/// Evaluate the handful of callables that appear in torch state dicts.
fn call(f: &V, a: Vec<V>) -> V {
    let V::Global(g) = f else { return V::Obj };
    match g.as_str() {
        "collections.OrderedDict" | "builtins.dict" => V::Dict(vec![]),
        "torch._utils._rebuild_tensor_v2" | "torch._utils._rebuild_tensor" => {
            // (storage, storage_offset, size, stride, ...)
            if let Some(V::Storage { key, dtype }) = a.get(0) {
                return V::Tensor {
                    key: key.clone(), dtype: *dtype,
                    offset: a.get(1).map(as_usize).unwrap_or(0),
                    size: a.get(2).map(as_usizes).unwrap_or_default(),
                    stride: a.get(3).map(as_usizes).unwrap_or_default(),
                };
            }
            V::Obj
        }
        "torch._utils._rebuild_parameter" | "torch._utils._rebuild_parameter_with_state" => a.into_iter().next().unwrap_or(V::Obj),
        _ => V::Obj,
    }
}

/// Walk the unpickled object and collect tensors with dotted names.
fn collect(v: &V, prefix: &str, out: &mut Vec<(String, V)>) {
    match v {
        V::Tensor { .. } => out.push((prefix.to_string(), v.clone())),
        V::Dict(items) => for (k, x) in items {
            let ks = match k { V::Str(s) => s.clone(), V::Int(n) => n.to_string(), _ => continue };
            let p = if prefix.is_empty() { ks } else { format!("{prefix}.{ks}") };
            collect(x, &p, out);
        },
        V::List(items) | V::Tuple(items) => for (n, x) in items.iter().enumerate() {
            let p = if prefix.is_empty() { n.to_string() } else { format!("{prefix}.{n}") };
            collect(x, &p, out);
        },
        _ => {}
    }
}

fn find_key<'a>(v: &'a V, key: &str) -> Option<&'a V> {
    if let V::Dict(items) = v { for (k, x) in items { if let V::Str(s) = k { if s == key { return Some(x); } } } }
    None
}

fn load_torch(b: Vec<u8>) -> Result<Container, String> {
    if &b[0..4] != b"PK\x03\x04" {
        return Err("this is a legacy (pre-1.6) PyTorch file. Re-save it once with a recent PyTorch:  torch.save(torch.load(path), path)  then open it again".into());
    }
    let files = read_zip(&b)?;
    let pkl_idx = files.iter().position(|f| f.name.ends_with("data.pkl"))
        .ok_or("zip archive has no data.pkl - not a torch.save checkpoint (TensorFlow .ckpt files aren't supported)")?;
    let prefix = files[pkl_idx].name[..files[pkl_idx].name.len() - "data.pkl".len()].to_string(); // e.g. "archive/"
    let e = &files[pkl_idx].entry;
    let root = pickle_run(&b[e.data_off..e.data_off + e.size])?;

    // pick the sub-tree that holds the model weights
    let mut subtree = &root;
    let mut where_ = String::new();
    for k in ["state_dict", "model_state_dict", "model", "module"] {
        if let Some(x) = find_key(&root, k) {
            if matches!(x, V::Dict(_)) { subtree = x; where_ = k.to_string(); break; }
        }
    }
    let mut found: Vec<(String, V)> = vec![];
    collect(subtree, "", &mut found);
    if found.is_empty() { return Err("no tensors found in this checkpoint".into()); }

    let mut entries: Vec<Entry> = vec![];
    let mut entry_of: HashMap<String, usize> = HashMap::new(); // storage key -> index in `entries`
    let mut slots: Vec<Slot> = vec![];
    let mut skipped: Vec<String> = vec![];
    let mut seen: HashMap<(String, usize, usize), String> = HashMap::new();
    for (name, t) in found {
        let V::Tensor { key, dtype, offset, size, stride } = t else { continue };
        let Some(dt) = dtype else { skipped.push(format!("{name} (non-float tensor)")); continue };
        let count: usize = size.iter().product();
        // row-major contiguous check
        let mut expect = 1usize;
        let mut contiguous = true;
        for (d, s) in size.iter().zip(stride.iter()).rev() { if *d != 1 && *s != expect { contiguous = false; } expect *= *d; }
        if !contiguous || (stride.len() != size.len() && !size.is_empty()) { skipped.push(format!("{name} (non-contiguous view)")); continue; }
        if count == 0 { continue; }
        if let Some(first) = seen.get(&(key.clone(), offset, count)) { skipped.push(format!("{name} (shares storage with {first})")); continue; }
        seen.insert((key.clone(), offset, count), name.clone());
        let zname = format!("{prefix}data/{key}");
        let zi = files.iter().position(|f| f.name == zname).ok_or_else(|| format!("checkpoint refers to storage '{zname}' which isn't in the archive"))?;
        let ei = match entry_of.get(&key) {
            Some(&x) => x,
            None => { entries.push(files[zi].entry.clone()); entry_of.insert(key.clone(), entries.len() - 1); entries.len() - 1 }
        };
        let en = &entries[ei];
        let byte_off = offset * dt.size();
        if byte_off + count * dt.size() > en.size { return Err(format!("tensor '{name}' extends past its storage")); }
        slots.push(Slot { name, dtype: dt, shape: size, offset: en.data_off + byte_off, count, zip_entry: Some(ei) });
    }
    if slots.is_empty() { return Err("checkpoint contains no float tensors".into()); }
    if !where_.is_empty() { skipped.insert(0, format!("(weights taken from the '{where_}' entry; optimizer state etc. left untouched)")); }
    // torch preserves module order in state_dict, which is already weight-then-bias per layer.
    Ok(Container { kind: Kind::Torch, bytes: b, slots, skipped, entries })
}

// ------------------------------------------------------------------ layout fallback

/// When the flat stream doesn't fit NL*(9*C*C+C) exactly, pick a (layers, channels) grid
/// big enough to hold it (<= 64 layers). The viewer pads the tail with zeros; the padding
/// is dropped again on save.
pub fn padded_layout(n: usize) -> (usize, usize) {
    let mut c = 1usize;
    loop {
        let sz = 9 * c * c + c;
        let nl = (n + sz - 1) / sz;
        if nl <= 64 { return (nl.max(1), c); }
        c += 1;
    }
}
