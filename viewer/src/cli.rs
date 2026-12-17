//! Headless commands: `--run`, `--verify`, `--diff` and `--info`.

use std::path::{Path, PathBuf};
use crate::formats;
use crate::receipt;
use crate::lang::interp::run_script_ex;
use crate::model::{Model, parse_model};

pub(crate) fn run_info(args: &[String]) {
    let Some(p) = args.first() else { eprintln!("usage: modelviewer --info <file>"); std::process::exit(2); };
    let bytes = match std::fs::read(p) {
        Ok(b) => b,
        Err(e) => { eprintln!("{p}: {e}"); std::process::exit(1); }
    };
    println!("sha256  {}", receipt::sha256_hex(&bytes));
    match formats::load(bytes) {
        Ok(Some(c)) => print!("{}", c.describe()),
        Ok(None) => println!("{p}: native checkpoint (RRN5 .bin or raw f32 array)"),
        Err(e) => { eprintln!("{p}: {e}"); std::process::exit(1); }
    }
}

pub(crate) fn same_file(a: &str, b: &Path) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(x), Ok(y)) => x == y,
        _ => a == b.display().to_string(),
    }
}

/// (values changed, values total, per-tensor summary of what differs from the loaded file)
pub(crate) fn change_report(m: &Model) -> (usize, usize, Vec<receipt::Change>) {
    let lay = m.layout();
    let (a, b) = (&m.tensors[0].data, &m.orig[0]);
    let n = a.len().min(b.len());
    let mut total = 0usize;
    let mut out = vec![];
    for s in &lay {
        let mut ch = 0usize;
        let mut sq = 0f64;
        for k in s.start..(s.start + s.count).min(n) {
            if a[k].to_bits() != b[k].to_bits() {
                let d = (a[k] - b[k]) as f64;
                ch += 1;
                sq += d * d;
            }
        }
        total += ch;
        if ch > 0 { out.push(receipt::Change { name: s.name.clone(), changed: ch, of: s.count, rms_delta: (sq / ch as f64).sqrt() }); }
    }
    let values: usize = lay.iter().map(|s| s.count).sum();
    (total, values, out)
}

pub(crate) fn run_headless(args: &[String]) {
    let mut script_path: Option<PathBuf> = None;
    let mut model_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut receipt_path: Option<PathBuf> = None;
    let mut apply = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => { i += 1; model_path = args.get(i).map(|s| PathBuf::from(s.as_str())); }
            "--out" => { i += 1; out_path = args.get(i).map(|s| PathBuf::from(s.as_str())); }
            "--receipt" => { i += 1; receipt_path = args.get(i).map(|s| PathBuf::from(s.as_str())); }
            "--apply" => { apply = true; }
            s => { if script_path.is_none() { script_path = Some(PathBuf::from(s)); } }
        }
        i += 1;
    }
    let Some(script_path) = script_path else {
        eprintln!("usage: modelviewer --run <script.weave> [--model <file.bin|.safetensors|.pt|.ckpt>] [--apply] [--out <file>] [--receipt <file.json>]");
        std::process::exit(2);
    };
    if receipt_path.is_some() && !apply {
        eprintln!("--receipt describes a saved file, so it needs --apply (and --out <new file>)");
        std::process::exit(2);
    }
    let script = match std::fs::read_to_string(&script_path) {
        Ok(s) => s,
        Err(e) => { eprintln!("{}: {e}", script_path.display()); std::process::exit(1); }
    };
    let mut inputs: Vec<(String, String, String)> = vec![]; // (role, path, sha256)
    let model: Option<Model> = match &model_path {
        Some(p) => {
            let bytes = match std::fs::read(p) {
                Ok(b) => b,
                Err(e) => { eprintln!("{}: {e}", p.display()); std::process::exit(1); }
            };
            inputs.push(("model".to_string(), p.display().to_string(), receipt::sha256_hex(&bytes)));
            let name = p.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            match parse_model(name, &bytes) {
                Ok(m) => Some(m),
                Err(e) => { eprintln!("{}: {e}", p.display()); std::process::exit(1); }
            }
        }
        None => None,
    };
    match run_script_ex(model.as_ref(), &script) {
        Err(e) => { eprintln!("{e}"); std::process::exit(1); }
        Ok((data, log, imported, imps)) => {
            for l in &log { println!("{l}"); }
            for (p, h) in imps { inputs.push(("import".to_string(), p, h)); }
            let final_model = match imported {
                Some(mut m) => { m.apply(data); Some(m) }
                None => model.map(|mut m| { m.apply(data); m }),
            };
            if apply {
                match final_model {
                    Some(m) => {
                        let default = format!("edited.{}", m.save_ext());
                        let out = out_path.or(model_path).unwrap_or_else(|| PathBuf::from(default));
                        let bytes = match m.encode() {
                            Ok(b) => b,
                            Err(e) => { eprintln!("{}: {e}", out.display()); std::process::exit(1); }
                        };
                        if receipt_path.is_some() && inputs.iter().any(|(_, p, _)| same_file(p, &out)) {
                            eprintln!("--receipt: saving would overwrite an input file, so the edit could not be replayed. Pass --out <a new file>.");
                            std::process::exit(2);
                        }
                        if let Err(e) = std::fs::write(&out, &bytes) {
                            eprintln!("{}: {e}", out.display());
                            std::process::exit(1);
                        }
                        println!("saved {}", out.display());
                        if let Some(rp) = receipt_path {
                            let (total_changed, total_values, tensors) = change_report(&m);
                            let rd = receipt::ReceiptData {
                                script: script.clone(), inputs, out_path: out.display().to_string(),
                                out_sha: receipt::sha256_hex(&bytes), out_format: m.save_ext().to_string(), out_bytes: bytes.len(),
                                total_changed, total_values, tensors,
                            };
                            match std::fs::write(&rp, receipt::to_json(&rd)) {
                                Ok(()) => println!("receipt {}  (output sha256 {})", rp.display(), rd.out_sha),
                                Err(e) => { eprintln!("{}: {e}", rp.display()); std::process::exit(1); }
                            }
                        }
                    }
                    None => { eprintln!("nothing to save: the script never loaded a model (use  import \"path\"  or pass --model)"); std::process::exit(1); }
                }
            }
        }
    }
}

/// `modelviewer --verify receipt.json [--model base] [--output edited] [--tolerance x] [--root dir]`
pub(crate) fn run_verify(args: &[String]) {
    let (mut receipt_file, mut model_override, mut output_file, mut root): (Option<String>, Option<String>, Option<String>, Option<String>) = (None, None, None, None);
    let mut tol = 0.0f64;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => { i += 1; model_override = args.get(i).cloned(); }
            "--output" => { i += 1; output_file = args.get(i).cloned(); }
            "--root" => { i += 1; root = args.get(i).cloned(); }
            "--tolerance" => { i += 1; tol = args.get(i).and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0); }
            s => { if receipt_file.is_none() { receipt_file = Some(s.to_string()); } }
        }
        i += 1;
    }
    let Some(receipt_file) = receipt_file else {
        eprintln!("usage: modelviewer --verify <receipt.json> [--model <base file>] [--output <edited file>] [--tolerance <x>] [--root <dir>]");
        std::process::exit(2);
    };
    if let Some(r) = &root {
        if let Err(e) = std::env::set_current_dir(r) { eprintln!("--root {r}: {e}"); std::process::exit(2); }
    }
    let text = match std::fs::read_to_string(&receipt_file) {
        Ok(t) => t,
        Err(e) => { eprintln!("{receipt_file}: {e}"); std::process::exit(1); }
    };
    let j = match formats::parse_json(&text) {
        Ok(j) => j,
        Err(e) => { eprintln!("{receipt_file}: not a valid receipt ({e})"); std::process::exit(1); }
    };
    let mut ok = true;
    let script = j.get("script").and_then(|x| x.as_str()).unwrap_or("").to_string();
    let want_script = j.get("script_sha256").and_then(|x| x.as_str()).unwrap_or("");
    if receipt::sha256_hex(script.as_bytes()) == want_script { println!("[ok]   script hash matches the receipt"); }
    else { println!("[FAIL] the script stored in the receipt was altered (hash mismatch)"); ok = false; }
    if let Some(p) = j.get("platform").and_then(|x| x.as_str()) {
        if p != receipt::platform() {
            println!("[note] receipt made on {p}, replaying on {}: exp/log/sin/cos/tanh/pow may differ in the last bit; consider --tolerance", receipt::platform());
        }
    }
    let mut model: Option<Model> = None;
    for inp in j.get("inputs").and_then(|x| x.as_arr()).cloned().unwrap_or_default() {
        let role = inp.get("role").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let path = inp.get("path").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let want = inp.get("sha256").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let used = if role == "model" { model_override.clone().unwrap_or(path.clone()) } else { path.clone() };
        match std::fs::read(&used) {
            Err(e) => { println!("[FAIL] input {used}: {e}"); ok = false; }
            Ok(bytes) => {
                let got = receipt::sha256_hex(&bytes);
                if got == want { println!("[ok]   input {used} matches the original (sha256)"); }
                else { println!("[FAIL] input {used} is not the original file (expected {want}, got {got})"); ok = false; }
                if role == "model" && ok {
                    let name = Path::new(&used).file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                    match parse_model(name, &bytes) {
                        Ok(m) => model = Some(m),
                        Err(e) => { println!("[FAIL] {used}: {e}"); ok = false; }
                    }
                }
            }
        }
    }
    if !ok { println!("RESULT: FAIL (script or inputs do not match the receipt; replay skipped)"); std::process::exit(1); }
    let (data, _log, imported, _imps) = match run_script_ex(model.as_ref(), &script) {
        Ok(x) => x,
        Err(e) => { println!("[FAIL] replay failed: {e}"); println!("RESULT: FAIL"); std::process::exit(1); }
    };
    let final_model = match imported {
        Some(mut m) => { m.apply(data); Some(m) }
        None => model.map(|mut m| { m.apply(data); m }),
    };
    let Some(fm) = final_model else { println!("[FAIL] the script produced no model"); println!("RESULT: FAIL"); std::process::exit(1); };
    let bytes = match fm.encode() {
        Ok(b) => b,
        Err(e) => { println!("[FAIL] could not encode the replayed model: {e}"); println!("RESULT: FAIL"); std::process::exit(1); }
    };
    let got = receipt::sha256_hex(&bytes);
    let want_out = j.get("output").and_then(|o| o.get("sha256")).and_then(|x| x.as_str()).unwrap_or("").to_string();
    let exact = got == want_out;
    if exact { println!("[ok]   replay reproduces the output byte for byte (sha256 {got})"); }
    else { println!("[FAIL] replay produced different bytes (expected {want_out}, got {got})"); }
    let mut within = false;
    let mut out_ok = true;
    if let Some(of) = &output_file {
        match std::fs::read(of) {
            Err(e) => { println!("[FAIL] output file {of}: {e}"); out_ok = false; }
            Ok(b) => {
                if receipt::sha256_hex(&b) == want_out { println!("[ok]   output file {of} matches the receipt (sha256)"); }
                else { println!("[FAIL] output file {of} does not match the receipt"); out_ok = false; }
                if !exact && tol > 0.0 {
                    let name = Path::new(of).file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                    if let Ok(shipped) = parse_model(name, &b) {
                        let (x, y) = (&shipped.tensors[0].data, &fm.tensors[0].data);
                        if x.len() == y.len() {
                            let mx = x.iter().zip(y.iter()).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max);
                            println!("[info] largest per-value difference between replay and the shipped file: {mx:e} (tolerance {tol:e})");
                            within = (mx as f64) <= tol;
                        }
                    }
                }
            }
        }
    }
    if exact && out_ok { println!("RESULT: PASS"); }
    else if within { println!("RESULT: PASS (within tolerance, not bit-exact)"); }
    else { println!("RESULT: FAIL"); std::process::exit(1); }
}

/// `modelviewer --diff base edited` - per-tensor summary of what changed between two checkpoints.
pub(crate) fn run_diff(args: &[String]) {
    if args.len() < 2 { eprintln!("usage: modelviewer --diff <base> <edited>"); std::process::exit(2); }
    let load = |p: &str| -> Model {
        match std::fs::read(p) {
            Ok(b) => {
                let name = Path::new(p).file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                match parse_model(name, &b) {
                    Ok(m) => m,
                    Err(e) => { eprintln!("{p}: {e}"); std::process::exit(1); }
                }
            }
            Err(e) => { eprintln!("{p}: {e}"); std::process::exit(1); }
        }
    };
    let (a, b) = (load(&args[0]), load(&args[1]));
    let (da, db) = (&a.tensors[0].data, &b.tensors[0].data);
    if da.len() != db.len() {
        eprintln!("the files hold different numbers of values ({} vs {}), so they can't be compared element by element", da.len(), db.len());
        std::process::exit(1);
    }
    let lay = a.layout();
    println!("{:<52} {:>10} {:>10} {:>12} {:>12}", "tensor", "changed", "of", "rms delta", "max |delta|");
    let (mut total, mut touched) = (0usize, 0usize);
    for s in &lay {
        let (mut ch, mut sq, mut mx) = (0usize, 0f64, 0f32);
        for k in s.start..(s.start + s.count).min(da.len()) {
            if da[k].to_bits() != db[k].to_bits() {
                let d = db[k] - da[k];
                ch += 1;
                sq += (d as f64) * (d as f64);
                if d.abs() > mx { mx = d.abs(); }
            }
        }
        if ch > 0 {
            println!("{:<52} {:>10} {:>10} {:>12.3e} {:>12.3e}", s.name, ch, s.count, (sq / ch as f64).sqrt(), mx);
            total += ch;
            touched += 1;
        }
    }
    println!("{total} values changed in {touched} of {} tensors", lay.len());
}
