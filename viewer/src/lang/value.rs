//! Runtime values and the small functions that print, compare and combine them.

use crate::lang::select::Sel;

#[derive(Clone)]
pub(crate) enum Val { Num(f64), Bool(bool), Str(String), List(Vec<Val>), View(Sel), Kernel([f32; 9]), None, Func(usize) }

pub(crate) fn tname(v: &Val) -> &'static str {
    match v {
        Val::Num(_) => "number", Val::Bool(_) => "bool", Val::Str(_) => "word/text", Val::List(_) => "list",
        Val::View(_) => "weight selection", Val::Kernel(_) => "kernel", Val::None => "nothing", Val::Func(_) => "function",
    }
}

pub(crate) fn fnum(x: f64) -> String {
    if !x.is_finite() { return format!("{x}"); }
    if x.fract() == 0.0 && x.abs() < 1e15 { return format!("{}", x as i64); }
    let s = format!("{:.5}", x);
    let s = s.trim_end_matches('0').trim_end_matches('.').to_string();
    if s.is_empty() || s == "-" { "0".to_string() } else { s }
}

pub(crate) fn show(v: &Val) -> String {
    match v {
        Val::Num(n) => fnum(*n),
        Val::Bool(b) => if *b { "true".into() } else { "false".into() },
        Val::Str(s) => s.clone(),
        Val::List(l) => format!("[{}]", l.iter().map(show).collect::<Vec<_>>().join(" ")),
        Val::View(_) => "<weight selection>".into(),
        Val::Kernel(k) => format!("kernel[{} {} {} / {} {} {} / {} {} {}]", fnum(k[0] as f64), fnum(k[1] as f64), fnum(k[2] as f64), fnum(k[3] as f64), fnum(k[4] as f64), fnum(k[5] as f64), fnum(k[6] as f64), fnum(k[7] as f64), fnum(k[8] as f64)),
        Val::None => "nothing".into(),
        Val::Func(_) => "<function>".into(),
    }
}

pub(crate) fn truthy(v: &Val) -> bool {
    match v {
        Val::Num(n) => *n != 0.0, Val::Bool(b) => *b, Val::Str(s) => !s.is_empty(), Val::List(l) => !l.is_empty(),
        Val::None => false, _ => true,
    }
}

pub(crate) fn veq(a: &Val, b: &Val) -> bool {
    match (a, b) {
        (Val::Num(x), Val::Num(y)) => x == y,
        (Val::Bool(x), Val::Bool(y)) => x == y,
        (Val::Bool(x), Val::Num(y)) | (Val::Num(y), Val::Bool(x)) => (*x as i64 as f64) == *y,
        (Val::Str(x), Val::Str(y)) => x == y,
        (Val::None, Val::None) => true,
        (Val::List(x), Val::List(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| veq(p, q)),
        _ => false,
    }
}

pub(crate) fn to_int(v: &Val) -> Result<i64, String> {
    match v {
        Val::Num(n) if n.is_finite() && n.fract() == 0.0 => Ok(*n as i64),
        Val::Bool(b) => Ok(*b as i64),
        Val::Num(n) => Err(format!("expected a whole number, got {}", fnum(*n))),
        o => Err(format!("expected a whole number, got a {}", tname(o))),
    }
}

pub(crate) fn idx_of(v: &Val, len: usize, what: &str) -> Result<usize, String> {
    let n = to_int(v)?;
    let k = if n < 0 { n + len as i64 } else { n };
    if k < 0 || k >= len as i64 { return Err(format!("{what} {n} is out of range (valid: 0..{} or -1..-{len})", len.saturating_sub(1))); }
    Ok(k as usize)
}

pub(crate) fn argn(av: &[Val], k: usize, name: &str) -> Result<f64, String> {
    match av.get(k) {
        Some(Val::Num(n)) => Ok(*n),
        Some(Val::Bool(b)) => Ok(*b as i64 as f64),
        Some(o) => Err(format!("'{name}': argument {} must be a number, got a {}", k + 1, tname(o))),
        None => Err(format!("'{name}' is missing argument {}", k + 1)),
    }
}

pub(crate) fn nums_of(av: &[Val]) -> Result<Vec<f64>, String> {
    let src: Vec<Val> = if av.len() == 1 { if let Val::List(l) = &av[0] { l.clone() } else { av.to_vec() } } else { av.to_vec() };
    src.iter().map(|v| match v { Val::Num(n) => Ok(*n), o => Err(format!("expected numbers, got a {}", tname(o))) }).collect()
}

pub(crate) fn tap_name(s: &str) -> Option<Vec<usize>> {
    Some(match s.to_lowercase().as_str() {
        "center" | "mc" => vec![4],
        "ring" => vec![0, 1, 2, 3, 5, 6, 7, 8],
        "edges" => vec![1, 3, 5, 7],
        "corners" => vec![0, 2, 6, 8],
        "all" | "*" => (0..9).collect(),
        "tl" => vec![0], "tc" => vec![1], "tr" => vec![2],
        "ml" => vec![3], "mr" => vec![5],
        "bl" => vec![6], "bc" => vec![7], "br" => vec![8],
        _ => return None,
    })
}

pub(crate) fn arith(op: &str, l: &Val, r: &Val) -> Result<Val, String> {
    match (l, r) {
        (Val::Num(a), Val::Num(b)) => {
            let (a, b) = (*a, *b);
            Ok(match op {
                "+" => Val::Num(a + b),
                "-" => Val::Num(a - b),
                "*" => Val::Num(a * b),
                "/" => { if b == 0.0 { return Err("division by zero".into()); } Val::Num(a / b) }
                "%" => { if b == 0.0 { return Err("modulo by zero".into()); } Val::Num(a - b * (a / b).floor()) }
                "^" => Val::Num(a.powf(b)),
                "==" => Val::Bool(a == b),
                "!=" => Val::Bool(a != b),
                "<" => Val::Bool(a < b),
                ">" => Val::Bool(a > b),
                "<=" => Val::Bool(a <= b),
                ">=" => Val::Bool(a >= b),
                _ => return Err(format!("can't use '{op}' between two numbers")),
            })
        }
        (Val::Str(a), Val::Str(b)) => Ok(match op {
            "+" => Val::Str(format!("{a}{b}")),
            "==" => Val::Bool(a == b),
            "!=" => Val::Bool(a != b),
            "<" => Val::Bool(a < b),
            ">" => Val::Bool(a > b),
            _ => return Err(format!("can't use '{op}' between two texts")),
        }),
        (Val::List(a), Val::List(b)) if op == "+" => { let mut v = a.clone(); v.extend(b.iter().cloned()); Ok(Val::List(v)) }
        (Val::Kernel(a), Val::Kernel(b)) if op == "+" || op == "-" => {
            let mut k = *a;
            for j in 0..9 { k[j] = if op == "+" { a[j] + b[j] } else { a[j] - b[j] }; }
            Ok(Val::Kernel(k))
        }
        (Val::Kernel(a), Val::Num(b)) if op == "*" || op == "/" => {
            if op == "/" && *b == 0.0 { return Err("division by zero".into()); }
            let f = if op == "*" { *b as f32 } else { 1.0 / *b as f32 };
            Ok(Val::Kernel(a.map(|x| x * f)))
        }
        (Val::Num(a), Val::Kernel(b)) if op == "*" => Ok(Val::Kernel(b.map(|x| x * *a as f32))),
        _ if op == "==" => Ok(Val::Bool(veq(l, r))),
        _ if op == "!=" => Ok(Val::Bool(!veq(l, r))),
        _ => Err(format!("can't use '{op}' between a {} and a {}", tname(l), tname(r))),
    }
}
