//! `build-root`: Rust port of `g2_build_root_v1.py` (Python remains the oracle).
//! Stage 1 (parallel, ordered): parse + tokenize + hash each document of a 4000-row batch.
//! Stage 2 (sequential): shard/group first-appearance ids, sidecar and `.bin` writes.
//! Stage 3: raw sidecars -> `.npy`, cluster remap, groups.tsv, manifest.

use rayon::prelude::*;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, hash_map::Entry};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use tokenizers::Tokenizer;
use unicode_normalization::UnicodeNormalization;

use crate::py_space;

const BATCH: usize = 4000;
const CH: usize = 1 << 22;
const META_SIZE: usize = 40;
const META_DESCR: &str = "[('source_id', '<u4'), ('shard_id', '<u4'), ('source_group_id', '<u4'), ('quality_score', '<f4'), ('quality_int', '|u1'), ('policy_screen_version', '<u2'), ('near_dup_cluster_id', '<u8'), ('token_count', '<u4'), ('holdout_flag', '|u1'), ('fasttext_score', '<f4'), ('language_score', '<f4')]";
const CLUSTER_OFFSET: usize = 19;

fn e<T: std::fmt::Display>(x: T) -> String {
    x.to_string()
}

// ---------- Python-compatible json.dumps ----------

fn py_float(f: f64) -> String {
    if f.is_nan() {
        return "NaN".into();
    }
    if f.is_infinite() {
        return if f > 0.0 { "Infinity" } else { "-Infinity" }.into();
    }
    if f == 0.0 {
        return if f.is_sign_negative() { "-0.0" } else { "0.0" }.into();
    }
    let mut s = format!("{:e}", f);
    let mantissa = s.split_once('e').unwrap().0;
    let significant_digits = mantissa.bytes().filter(u8::is_ascii_digit).count();
    let last_digit = mantissa.bytes().rev().find(u8::is_ascii_digit).unwrap();
    if last_digit % 2 == 1 {
        // Rust and Python can choose different equally short round-tripping
        // decimals at an exact midpoint. Python's repr uses ties-to-even.
        let rounded = format!("{:.*e}", significant_digits - 1, f);
        let rounded_last = rounded
            .split_once('e')
            .unwrap()
            .0
            .bytes()
            .rev()
            .find(u8::is_ascii_digit)
            .unwrap();
        if rounded_last % 2 == 0
            && rounded
                .parse::<f64>()
                .is_ok_and(|parsed| parsed.to_bits() == f.to_bits())
        {
            s = rounded;
        }
    }
    let (mant, exp) = s.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let neg = mant.starts_with('-');
    let digits: String = mant.chars().filter(|c| c.is_ascii_digit()).collect();
    let mut out = String::new();
    if neg {
        out.push('-');
    }
    if (-4..16).contains(&exp) {
        if exp >= 0 {
            let n = exp as usize + 1;
            if digits.len() <= n {
                out.push_str(&digits);
                out.push_str(&"0".repeat(n - digits.len()));
                out.push_str(".0");
            } else {
                out.push_str(&digits[..n]);
                out.push('.');
                out.push_str(&digits[n..]);
            }
        } else {
            out.push_str("0.");
            out.push_str(&"0".repeat((-exp - 1) as usize));
            out.push_str(&digits);
        }
    } else {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push('e');
        out.push(if exp < 0 { '-' } else { '+' });
        out.push_str(&format!("{:02}", exp.abs()));
    }
    out
}

fn py_str(s: &str, ascii: bool, o: &mut String) {
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            '\u{8}' => o.push_str("\\b"),
            '\u{c}' => o.push_str("\\f"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c if ascii && !(' '..='~').contains(&c) => {
                let mut buf = [0_u16; 2];
                for u in c.encode_utf16(&mut buf) {
                    o.push_str(&format!("\\u{:04x}", u));
                }
            }
            c => o.push(c),
        }
    }
    o.push('"');
}

/// Equivalent of `json.dumps(v, ensure_ascii=ascii, indent=indent, sort_keys=sort)`.
pub(crate) fn dump(
    v: &Value,
    o: &mut String,
    ascii: bool,
    indent: Option<usize>,
    sort: bool,
    level: usize,
) {
    let nl = |o: &mut String, l: usize| {
        if let Some(i) = indent {
            o.push('\n');
            o.push_str(&" ".repeat(i * l));
        }
    };
    match v {
        Value::Null => o.push_str("null"),
        Value::Bool(b) => o.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if n.is_i64() || n.is_u64() {
                o.push_str(&n.to_string());
            } else {
                o.push_str(&py_float(n.as_f64().unwrap()));
            }
        }
        Value::String(s) => py_str(s, ascii, o),
        Value::Array(a) => {
            if a.is_empty() {
                o.push_str("[]");
                return;
            }
            o.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    o.push(',');
                    if indent.is_none() {
                        o.push(' ');
                    }
                }
                nl(o, level + 1);
                dump(x, o, ascii, indent, sort, level + 1);
            }
            nl(o, level);
            o.push(']');
        }
        Value::Object(m) => {
            if m.is_empty() {
                o.push_str("{}");
                return;
            }
            let mut items: Vec<(&String, &Value)> = m.iter().collect();
            if sort {
                items.sort_by(|a, b| a.0.cmp(b.0));
            }
            o.push('{');
            for (i, (k, x)) in items.into_iter().enumerate() {
                if i > 0 {
                    o.push(',');
                    if indent.is_none() {
                        o.push(' ');
                    }
                }
                nl(o, level + 1);
                py_str(k, ascii, o);
                o.push_str(": ");
                dump(x, o, ascii, indent, sort, level + 1);
            }
            nl(o, level);
            o.push('}');
        }
    }
}

fn dumps(v: &Value, ascii: bool) -> String {
    let mut o = String::new();
    dump(v, &mut o, ascii, None, false, 0);
    o
}

fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().map(|x| x != 0.0).unwrap_or(true),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(m)) => !m.is_empty(),
    }
}

// ---------- .npy ----------

fn npy_header(descr: &str, n: u64) -> Vec<u8> {
    let header = format!("{{'descr': {descr}, 'fortran_order': False, 'shape': ({n},), }}");
    let hlen = header.len() + 1;
    let padlen = 64 - ((10 + hlen) % 64);
    let mut h = Vec::new();
    h.extend_from_slice(b"\x93NUMPY\x01\x00");
    h.extend_from_slice(&((hlen + padlen) as u16).to_le_bytes());
    h.extend_from_slice(header.as_bytes());
    h.extend(std::iter::repeat_n(b' ', padlen));
    h.push(b'\n');
    h
}

// ---------- helpers ----------

fn canonical(s: &str) -> String {
    let t = s.replace("\r\n", "\n").replace('\r', "\n");
    let n: String = t.nfc().collect();
    n.trim_matches(py_space).to_string()
}

fn hash_to_val(h: &str, ppm: i64, salt: &str) -> bool {
    let d = Sha256::digest(format!("{salt}:{h}").as_bytes());
    let v = u64::from_be_bytes(d[..8].try_into().unwrap()) % 1_000_000;
    (v as i128) < ppm as i128
}

pub(crate) fn sha_file(p: &Path) -> Result<String, String> {
    let mut f = File::open(p).map_err(e)?;
    let mut h = Sha256::new();
    let mut buf = vec![0_u8; 4 << 20];
    loop {
        let n = f.read(&mut buf).map_err(e)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex(&h.finalize()))
}

pub(crate) fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn as_int(v: &Value) -> Option<i64> {
    match v {
        Value::Number(n) => n.as_i64().or_else(|| n.as_f64().map(|f| f.trunc() as i64)),
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}

fn as_float(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}

fn opt_f32(m: &Map<String, Value>, key: &str) -> Result<f32, String> {
    match m.get(key) {
        None | Some(Value::Null) => Ok(f32::NAN),
        Some(v) => as_float(v).map(|f| f as f32).ok_or(format!("bad {key}")),
    }
}

pub(crate) fn write_text(w: &mut impl Write, s: &str) -> Result<(), String> {
    if cfg!(windows) {
        w.write_all(s.replace('\n', "\r\n").as_bytes()).map_err(e)
    } else {
        w.write_all(s.as_bytes()).map_err(e)
    }
}

struct Ctx {
    tok: Tokenizer,
    eos: u32,
    src_ids: HashMap<String, u32>,
    ppm: i64,
    salt: String,
    profile: bool,
}

struct Prepared {
    source_name: String,
    src_id: u32,
    shard: String,
    group: Option<String>, // None when falsy
    ids: Vec<u8>,          // u16 LE
    n_tok: u32,
    sha: [u8; 32],
    hold: u8,
    qs: f32,
    qi: u8,
    ft: f32,
    ls: f32,
    cluster: u64,
    pos: u64,
    docmeta_json: String,
    canonical_sha_ns: u64,
    docmeta_json_ns: u64,
}

fn prepare(b: Value, ids: &[u32], c: &Ctx, doc_ordinal: i64) -> Result<Prepared, String> {
    let text = b["text"].as_str().ok_or("missing text")?;
    let id = b["id"].as_str().ok_or("missing id")?;
    let source_name = id.split(':').next().unwrap().to_string();
    let m = b["meta"].as_object().ok_or("missing meta")?;
    let mut ids16: Vec<u8> = Vec::with_capacity((ids.len() + 1) * 2);
    for &t in ids.iter().chain(std::iter::once(&c.eos)) {
        if t >= 8192 {
            return Err("token outside vocab".into());
        }
        ids16.extend_from_slice(&(t as u16).to_le_bytes());
    }
    let n_tok = (ids16.len() / 2) as u32;
    let srcname = id.split(':').next().unwrap();
    let shard = match m.get("shard") {
        None => "unknown".to_string(),
        Some(Value::String(s)) => s.clone(),
        Some(_) => return Err(format!("non-string shard metadata: {id}")),
    };
    if shard == "unknown" {
        return Err(format!(
            "document without shard metadata (backfill first): {id}"
        ));
    }
    let src_id = *c
        .src_ids
        .get(srcname)
        .ok_or(format!("unknown source {srcname}"))?;
    let gv = b.get("source_group").ok_or("missing source_group")?;
    let group = match gv {
        Value::Null => None,
        Value::String(s) if s.is_empty() => None,
        Value::String(s) => Some(s.clone()),
        _ => return Err("non-string source_group".into()),
    };
    let qi = match m.get("edu_int_score") {
        None | Some(Value::Null) => 255,
        Some(v) => {
            let i = as_int(v).ok_or("bad edu_int_score")?;
            u8::try_from(i).map_err(|_| "edu_int_score out of range")?
        }
    };
    let hold = (hash_to_val(group.as_deref().unwrap_or(&id), c.ppm, &c.salt) as u8)
        | if truthy(m.get("persona_marker")) {
            4
        } else {
            0
        };
    let null = Value::Null;
    let docmeta_json_start = c.profile.then(Instant::now);
    let mut docmeta_json = String::with_capacity(id.len() + shard.len() + 128);
    docmeta_json.push_str(&format!("{{\"doc_ordinal\": {doc_ordinal}, \"id\": "));
    py_str(&id, false, &mut docmeta_json);
    docmeta_json.push_str(", \"source_group\": ");
    docmeta_json.push_str(&dumps(gv, false));
    docmeta_json.push_str(", \"shard\": ");
    py_str(&shard, false, &mut docmeta_json);
    for (k, key) in [
        ("row", "row"),
        ("url", "origin_url"),
        ("host", "host"),
        ("title", "title"),
    ] {
        docmeta_json.push_str(&format!(", \"{k}\": "));
        docmeta_json.push_str(&dumps(m.get(key).unwrap_or(&null), false));
    }
    docmeta_json.push_str("}\n");
    let docmeta_json_ns = docmeta_json_start.map_or(0, |start| start.elapsed().as_nanos() as u64);
    let canonical_start = c.profile.then(Instant::now);
    let canonical_sha = Sha256::digest(canonical(text).as_bytes()).into();
    let canonical_sha_ns = canonical_start.map_or(0, |start| start.elapsed().as_nanos() as u64);
    Ok(Prepared {
        source_name,
        src_id,
        shard,
        group,
        ids: ids16,
        n_tok,
        sha: canonical_sha,
        hold,
        qs: opt_f32(m, "edu_score")?,
        qi,
        ft: opt_f32(m, "fasttext_score")?,
        ls: opt_f32(m, "language_score")?,
        cluster: b["cluster"].as_u64().ok_or("bad cluster")?,
        pos: b["pos"].as_u64().ok_or("bad pos")?,
        docmeta_json,
        canonical_sha_ns,
        docmeta_json_ns,
    })
}

struct Args {
    final_dir: PathBuf,
    out: PathBuf,
    tok: PathBuf,
    registry: PathBuf,
    files: Vec<String>,
    family: String,
    val_ppm: i64,
    salt: String,
    threads: usize,
}

fn parse_args(args: &[String]) -> Result<Args, String> {
    let (mut pos, mut family, mut ppm, mut salt, mut threads) = (
        Vec::new(),
        "general".to_string(),
        30000_i64,
        "t64-v2-1996".to_string(),
        4_usize,
    );
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        let (flag, inline) = match a.split_once('=') {
            Some((f, v)) if f.starts_with("--") => (f, Some(v.to_string())),
            _ => (a.as_str(), None),
        };
        if matches!(flag, "--family" | "--val-ppm" | "--salt" | "--threads") {
            let v = match inline {
                Some(v) => v,
                None => {
                    i += 1;
                    args.get(i)
                        .cloned()
                        .ok_or(format!("{flag} needs a value"))?
                }
            };
            match flag {
                "--family" => family = v,
                "--salt" => salt = v,
                "--val-ppm" => ppm = v.parse().map_err(|x| format!("bad --val-ppm: {x}"))?,
                _ => threads = v.parse().map_err(|x| format!("bad --threads: {x}"))?,
            }
        } else if a.starts_with("--") && a.len() > 2 {
            return Err(format!("unrecognized argument {a}"));
        } else {
            pos.push(a.clone());
        }
        i += 1;
    }
    if pos.len() < 5 {
        return Err("build-root FINAL_DIR OUT_ROOT TOKENIZER_DIR REGISTRY.json file1.jsonl ... [--family F] [--val-ppm N] [--salt S] [--threads N]".into());
    }
    Ok(Args {
        final_dir: pos[0].clone().into(),
        out: pos[1].clone().into(),
        tok: pos[2].clone().into(),
        registry: pos[3].clone().into(),
        files: pos[4..].to_vec(),
        family,
        val_ppm: ppm,
        salt,
        threads,
    })
}

fn read_exact_vec(r: &mut impl Read, buf: &mut Vec<u8>, bytes: usize) -> Result<(), String> {
    buf.resize(bytes, 0);
    r.read_exact(buf).map_err(e)
}

pub fn run(args: &[String]) -> Result<(), String> {
    let a = parse_args(args)?;
    let profile = std::env::var_os("T64_PROFILE_PHASES").is_some();
    let root_wall_start = profile.then(Instant::now);
    let reg: Value =
        serde_json::from_str(&fs::read_to_string(&a.registry).map_err(e)?).map_err(e)?;
    if a.out.exists() {
        return Err("output exists".into());
    }
    fs::create_dir_all(&a.out).map_err(e)?;
    let tmp = a.out.join(".tmp");
    fs::create_dir(&tmp).map_err(e)?;
    let tok = Tokenizer::from_file(a.tok.join("tokenizer.json")).map_err(|x| x.to_string())?;
    if tok.get_vocab_size(true) != 8192 {
        return Err("expected frozen 8192 tokenizer".into());
    }
    let eos = tok
        .token_to_id("<|endoftext|>")
        .ok_or("tokenizer has no <|endoftext|>")?;
    let fam = a.family.clone();
    let sources = reg["sources"].as_array().ok_or("registry sources")?;
    let mut src_ids = HashMap::new();
    for (i, s) in sources.iter().enumerate() {
        src_ids.insert(
            s["name"].as_str().ok_or("source name")?.to_string(),
            i as u32,
        );
    }
    let counts: Value = serde_json::from_str(
        &fs::read_to_string(a.final_dir.join("dedup_counts.json")).map_err(e)?,
    )
    .map_err(e)?;
    let total_pos = as_int(&counts["total"])
        .ok_or("bad dedup_counts total")?
        .max(0) as usize;
    let ctx = Ctx {
        tok,
        eos,
        src_ids,
        ppm: a.val_ppm,
        salt: a.salt.clone(),
        profile,
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(a.threads)
        .build()
        .map_err(e)?;

    let (
        mut input_read_wall,
        mut parse_wall,
        mut tokenize_wall,
        mut prepare_wall,
        mut ordered_wall,
        mut write_wall,
    ) = (
        Duration::ZERO,
        Duration::ZERO,
        Duration::ZERO,
        Duration::ZERO,
        Duration::ZERO,
        Duration::ZERO,
    );
    let (mut canonical_sha_ns, mut docmeta_json_ns) = (0_u128, 0_u128);

    let mut shard_ids: Vec<((String, String), u32)> = Vec::new();
    let mut shard_map: HashMap<(String, String), u32> = HashMap::new();
    let mut groups: Vec<String> = Vec::new();
    let mut group_map: HashMap<String, u32> = HashMap::new();
    let mut pos2ord = vec![-1_i64; total_pos];
    let (mut off, mut nd) = (0_i64, 0_i64);
    {
        let mk = |n: &str| File::create(tmp.join(n)).map(BufWriter::new).map_err(e);
        let mut r_s = mk("start.raw")?;
        let mut r_l = mk("length.raw")?;
        let mut r_m = mk("meta.raw")?;
        let mut r_c = mk("cluster.raw")?;
        let mut shaf = mk(&format!("{fam}.doc_spans.sha256.bin"))?;
        let mut binf = mk(&format!("{fam}.bin"))?;
        let mut dm = mk("docmeta.jsonl")?;
        let mut flush = |batch: &mut Vec<Vec<u8>>,
                         spare_lines: &mut Vec<Vec<u8>>|
         -> Result<(), String> {
            if batch.is_empty() {
                return Ok(());
            }
            let first_ordinal = nd;
            let start = Instant::now();
            let records: Vec<Value> = pool
                .install(|| {
                    batch
                        .par_iter()
                        .map(|l| {
                            serde_json::from_slice(l).map_err(|x| format!("bad JSONL row: {x}"))
                        })
                        .collect::<Vec<Result<Value, String>>>()
                })
                .into_iter()
                .collect::<Result<_, _>>()?;
            parse_wall += start.elapsed();

            let texts: Vec<&str> = records
                .iter()
                .map(|b| b["text"].as_str().ok_or("missing text"))
                .collect::<Result<_, _>>()?;
            let start = Instant::now();
            let encodings = pool
                .install(|| ctx.tok.encode_batch(texts, false))
                .map_err(|x| x.to_string())?;
            tokenize_wall += start.elapsed();

            let start = Instant::now();
            let prepared: Vec<Result<Prepared, String>> = pool.install(|| {
                records
                    .into_par_iter()
                    .zip(encodings.into_par_iter())
                    .enumerate()
                    .map(|(i, (b, enc))| prepare(b, enc.get_ids(), &ctx, first_ordinal + i as i64))
                    .collect()
            });
            prepare_wall += start.elapsed();
            let prepared: Vec<Prepared> = prepared.into_iter().collect::<Result<_, _>>()?;
            let start = Instant::now();
            let rows = prepared.len();
            let bin_capacity = prepared.iter().map(|p| p.ids.len()).sum();
            let docmeta_capacity = prepared.iter().map(|p| p.docmeta_json.len()).sum();
            let mut start_bytes = Vec::with_capacity(rows * 8);
            let mut length_bytes = Vec::with_capacity(rows * 8);
            let mut meta_bytes = Vec::with_capacity(rows * META_SIZE);
            let mut cluster_bytes = Vec::with_capacity(rows * 8);
            let mut sha_bytes = Vec::with_capacity(rows * 32);
            let mut bin_bytes = Vec::with_capacity(bin_capacity);
            let mut docmeta_bytes = String::with_capacity(docmeta_capacity);
            for p in prepared {
                canonical_sha_ns += p.canonical_sha_ns as u128;
                docmeta_json_ns += p.docmeta_json_ns as u128;
                let key = (p.source_name, p.shard);
                let sid = match shard_map.entry(key) {
                    Entry::Occupied(entry) => *entry.get(),
                    Entry::Vacant(entry) => {
                        let next = shard_ids.len() as u32;
                        shard_ids.push((entry.key().clone(), next));
                        entry.insert(next);
                        next
                    }
                };
                let gid = match p.group {
                    None => 0,
                    Some(g) => match group_map.entry(g) {
                        Entry::Occupied(entry) => *entry.get(),
                        Entry::Vacant(entry) => {
                            let next = groups.len() as u32 + 1;
                            groups.push(entry.key().clone());
                            entry.insert(next);
                            next
                        }
                    },
                };
                let mut row = [0_u8; META_SIZE];
                row[0..4].copy_from_slice(&p.src_id.to_le_bytes());
                row[4..8].copy_from_slice(&sid.to_le_bytes());
                row[8..12].copy_from_slice(&gid.to_le_bytes());
                row[12..16].copy_from_slice(&p.qs.to_le_bytes());
                row[16] = p.qi;
                row[17..19].copy_from_slice(&1_u16.to_le_bytes());
                // 19..27 near_dup_cluster_id stays 0 until remap
                row[27..31].copy_from_slice(&p.n_tok.to_le_bytes());
                row[31] = p.hold;
                row[32..36].copy_from_slice(&p.ft.to_le_bytes());
                row[36..40].copy_from_slice(&p.ls.to_le_bytes());
                start_bytes.extend_from_slice(&off.to_le_bytes());
                length_bytes.extend_from_slice(&(p.n_tok as i64).to_le_bytes());
                meta_bytes.extend_from_slice(&row);
                cluster_bytes.extend_from_slice(&p.cluster.to_le_bytes());
                bin_bytes.extend_from_slice(&p.ids);
                sha_bytes.extend_from_slice(&p.sha);
                *pos2ord.get_mut(p.pos as usize).ok_or("pos out of range")? = nd;
                docmeta_bytes.push_str(&p.docmeta_json);
                off += p.n_tok as i64;
                nd += 1;
            }
            ordered_wall += start.elapsed();

            let start = Instant::now();
            r_s.write_all(&start_bytes).map_err(e)?;
            r_l.write_all(&length_bytes).map_err(e)?;
            r_m.write_all(&meta_bytes).map_err(e)?;
            r_c.write_all(&cluster_bytes).map_err(e)?;
            binf.write_all(&bin_bytes).map_err(e)?;
            shaf.write_all(&sha_bytes).map_err(e)?;
            write_text(&mut dm, &docmeta_bytes)?;
            write_wall += start.elapsed();
            for mut line in batch.drain(..) {
                line.clear();
                spare_lines.push(line);
            }
            Ok(())
        };
        let mut batch: Vec<Vec<u8>> = Vec::new();
        let mut spare_lines: Vec<Vec<u8>> = Vec::with_capacity(BATCH);
        let mut read_segment_start = profile.then(Instant::now);
        for name in &a.files {
            let mut f =
                BufReader::with_capacity(1 << 20, File::open(a.final_dir.join(name)).map_err(e)?);
            loop {
                let mut line = spare_lines.pop().unwrap_or_default();
                line.clear();
                if f.read_until(b'\n', &mut line).map_err(e)? == 0 {
                    spare_lines.push(line);
                    break;
                }
                std::str::from_utf8(&line).map_err(|x| format!("{name}: {x}"))?;
                batch.push(line);
                if batch.len() == BATCH {
                    if let Some(start) = read_segment_start {
                        input_read_wall += start.elapsed();
                    }
                    flush(&mut batch, &mut spare_lines)?;
                    read_segment_start = profile.then(Instant::now);
                }
            }
        }
        if let Some(start) = read_segment_start {
            input_read_wall += start.elapsed();
        }
        if !batch.is_empty() {
            flush(&mut batch, &mut spare_lines)?;
        }
        let flush_start = Instant::now();
        for w in [
            &mut r_s, &mut r_l, &mut r_m, &mut r_c, &mut shaf, &mut binf, &mut dm,
        ] {
            w.flush().map_err(e)?;
        }
        write_wall += flush_start.elapsed();
        // all writers drop here: handles are released before the raw files are unlinked below
    }
    let nd_u = nd as u64;

    // raw -> npy
    let npy_start = Instant::now();
    let copy_npy = |raw: &str,
                    name: &str,
                    descr: &str,
                    width: usize,
                    f: &mut dyn FnMut(&mut Vec<u8>, usize) -> Result<(), String>|
     -> Result<(), String> {
        let mut src = BufReader::with_capacity(1 << 20, File::open(tmp.join(raw)).map_err(e)?);
        let mut out = BufWriter::new(File::create(tmp.join(name)).map_err(e)?);
        out.write_all(&npy_header(descr, nd_u)).map_err(e)?;
        let mut buf = Vec::new();
        let mut i = 0;
        while i < nd as usize {
            let n = CH.min(nd as usize - i);
            read_exact_vec(&mut src, &mut buf, n * width)?;
            f(&mut buf, i)?;
            out.write_all(&buf).map_err(e)?;
            i += n;
        }
        out.flush().map_err(e)
    };
    let mut run_sum = 0_i64;
    copy_npy(
        "length.raw",
        &format!("{fam}.doc_spans.length.npy"),
        "'<i8'",
        8,
        &mut |_, _| Ok(()),
    )?;
    copy_npy(
        "start.raw",
        &format!("{fam}.doc_spans.start.npy"),
        "'<i8'",
        8,
        &mut |_, _| Ok(()),
    )?;
    copy_npy(
        "length.raw",
        &format!("{fam}.doc_spans.cumulative_starts.npy"),
        "'<i8'",
        8,
        &mut |buf, _| {
            for c in buf.chunks_exact_mut(8) {
                run_sum += (i64::from_le_bytes(c.try_into().unwrap()) - 1).max(0);
                c.copy_from_slice(&run_sum.to_le_bytes());
            }
            Ok(())
        },
    )?;
    {
        let mut csrc =
            BufReader::with_capacity(1 << 20, File::open(tmp.join("cluster.raw")).map_err(e)?);
        let mut cbuf = Vec::new();
        copy_npy(
            "meta.raw",
            &format!("{fam}.doc_spans.metadata.npy"),
            META_DESCR,
            META_SIZE,
            &mut |buf, _| {
                let n = buf.len() / META_SIZE;
                read_exact_vec(&mut csrc, &mut cbuf, n * 8)?;
                for k in 0..n {
                    let cl = u64::from_le_bytes(cbuf[k * 8..k * 8 + 8].try_into().unwrap());
                    if cl > 0 {
                        let v = *pos2ord
                            .get((cl - 1) as usize)
                            .ok_or("cluster index out of range")?
                            + 1;
                        let o = k * META_SIZE + CLUSTER_OFFSET;
                        buf[o..o + 8].copy_from_slice(&(v as u64).to_le_bytes());
                    }
                }
                Ok(())
            },
        )?;
    }
    drop(pos2ord);
    for t in ["start.raw", "length.raw", "meta.raw", "cluster.raw"] {
        fs::remove_file(tmp.join(t)).map_err(e)?;
    }
    let npy_finalize_wall = npy_start.elapsed();
    let manifest_start = Instant::now();
    {
        let mut f = BufWriter::new(File::create(tmp.join("groups.tsv")).map_err(e)?);
        write_text(&mut f, "source_group_id\tgroup_string\n")?;
        for (i, g) in groups.iter().enumerate() {
            write_text(&mut f, &format!("{}\t{g}\n", i + 1))?;
        }
        f.flush().map_err(e)?;
    }
    let mut srcs = Vec::new();
    for (i, s) in sources.iter().enumerate() {
        let mut m = Map::new();
        m.insert("source_id".into(), Value::from(i as u64));
        for (k, v) in s.as_object().ok_or("source entry")? {
            m.insert(k.clone(), v.clone());
        }
        srcs.push(Value::Object(m));
    }
    let empty = Value::Object(Map::new());
    let reg_shards = reg.get("shards").unwrap_or(&empty);
    let mut shards = Vec::new();
    let mut missing = Vec::new();
    for ((srcname, fname), sid) in &shard_ids {
        let ent = reg_shards
            .get(format!("{srcname}/{fname}"))
            .or_else(|| reg_shards.get(fname))
            .unwrap_or(&empty);
        let sha = ent.get("lfs_sha256");
        if !truthy(sha) {
            missing.push(fname.clone());
        }
        let mut m = Map::new();
        m.insert("shard_id".into(), Value::from(*sid));
        m.insert("source_id".into(), Value::from(ctx.src_ids[srcname]));
        m.insert("filename".into(), Value::from(fname.clone()));
        m.insert("lfs_sha256".into(), sha.cloned().unwrap_or(Value::Null));
        shards.push(Value::Object(m));
    }
    if !missing.is_empty() {
        missing.truncate(5);
        return Err(format!("shard without pinned LFS sha256: {missing:?}"));
    }
    let entries: Vec<_> = fs::read_dir(&tmp)
        .map_err(e)?
        .collect::<Result<_, _>>()
        .map_err(e)?;
    for p in entries {
        fs::rename(p.path(), a.out.join(p.file_name())).map_err(e)?;
    }
    fs::remove_dir(&tmp).map_err(e)?;
    let mut names: Vec<PathBuf> = fs::read_dir(&a.out)
        .map_err(e)?
        .map(|x| x.map(|x| x.path()))
        .collect::<Result<_, _>>()
        .map_err(e)?;
    names.sort();
    let hashed: Vec<Result<(String, String), String>> = names
        .par_iter()
        .map(|p| {
            Ok((
                p.file_name().unwrap().to_string_lossy().into_owned(),
                sha_file(p)?,
            ))
        })
        .collect();
    let mut files = Map::new();
    for h in hashed {
        let (n, s) = h?;
        files.insert(n, Value::from(s));
    }
    let mut policy = Map::new();
    policy.insert("policy_screen_version".into(), Value::from(1));
    if let Some(p) = reg.get("policy").and_then(Value::as_object) {
        for (k, v) in p {
            policy.insert(k.clone(), v.clone());
        }
    }
    let groups_sha = files["groups.tsv"].clone();
    let man = serde_json::json!({
        "schema": "t64-document-superset-root-v1", "pretrain_only": true, "family": fam, "docs": nd, "tokens": off,
        "tokenizer": {"vocab_size": 8192, "dtype": "uint16", "sha256": sha_file(&a.tok.join("tokenizer.json"))?},
        "document_index": {"schema": "t64-document-binary-index-v1"}, "files": files,
        "registries": {"sources": srcs, "shards": shards, "policy_screens": [policy], "source_groups": {"path": "groups.tsv", "sha256": groups_sha}},
        "input_files": a.files, "val_ppm": a.val_ppm, "salt_sha256": hex(&Sha256::digest(a.salt.as_bytes())),
        "content_exported_in_git": false
    });
    let mut text = String::new();
    dump(&man, &mut text, true, Some(1), true, 0);
    write_text(
        &mut File::create(a.out.join("build_manifest.json")).map_err(e)?,
        &text,
    )?;
    let manifest_wall = manifest_start.elapsed();
    let root_wall = root_wall_start.map_or(Duration::ZERO, |start| start.elapsed());
    println!("ROOT {nd} docs {off} tokens");
    if profile {
        eprintln!(
            "ROOT_PROFILE {}",
            serde_json::json!({
                "input_read_wall_s": input_read_wall.as_secs_f64(),
                "parse_batch_wall_s": parse_wall.as_secs_f64(),
                "tokenize_batch_wall_s": tokenize_wall.as_secs_f64(),
                "prepare_batch_wall_s": prepare_wall.as_secs_f64(),
                "canonical_sha_worker_cpu_s": canonical_sha_ns as f64 / 1e9,
                "docmeta_json_worker_cpu_s": docmeta_json_ns as f64 / 1e9,
                "ordered_mapping_and_concat_wall_s": ordered_wall.as_secs_f64(),
                "buffered_writes_and_flush_wall_s": write_wall.as_secs_f64(),
                "npy_finalize_wall_s": npy_finalize_wall.as_secs_f64(),
                "manifest_hash_and_rewrite_wall_s": manifest_wall.as_secs_f64(),
                "total_root_wall_s": root_wall.as_secs_f64(),
                "threads": a.threads,
                "documents": nd,
                "tokens": off
            })
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float_repr_matches_python() {
        for (f, s) in [
            (1.0, "1.0"),
            (0.1, "0.1"),
            (1e16, "1e+16"),
            (1.5e-5, "1.5e-05"),
            (123456789.125, "123456789.125"),
            (-0.0001, "-0.0001"),
            (1e15, "1000000000000000.0"),
            (2.5e-4, "0.00025"),
            (0.9401321411132812, "0.9401321411132812"),
        ] {
            assert_eq!(py_float(f), s);
        }
    }

    #[test]
    fn float_parse_and_repr_match_python_decimal() {
        let value: Value = serde_json::from_str("0.9174032211303711").unwrap();
        assert_eq!(py_float(value.as_f64().unwrap()), "0.9174032211303711");
    }

    #[test]
    fn npy_header_aligned() {
        for n in [0_u64, 1, 12345, 9_999_999_999] {
            assert_eq!(npy_header("'<i8'", n).len() % 64, 0);
            assert_eq!(npy_header(META_DESCR, n).len() % 64, 0);
        }
        assert_eq!(&npy_header("'<i8'", 3)[..10], b"\x93NUMPY\x01\x00\x76\x00");
    }

    #[test]
    fn json_escapes() {
        let v = serde_json::json!({"b": "é\u{7f}\u{1}\"\n😀", "a": [1, 2.5, null]});
        let mut o = String::new();
        dump(&v, &mut o, true, Some(1), true, 0);
        assert_eq!(
            o,
            "{\n \"a\": [\n  1,\n  2.5,\n  null\n ],\n \"b\": \"\\u00e9\\u007f\\u0001\\\"\\n\\ud83d\\ude00\"\n}"
        );
        assert_eq!(
            dumps(&v, false),
            "{\"b\": \"é\u{7f}\\u0001\\\"\\n😀\", \"a\": [1, 2.5, null]}"
        );
    }

    #[test]
    fn canonical_matches_python_rules() {
        assert_eq!(canonical("\u{a0} e\u{301}\r\nx\r \u{1c}"), "é\nx");
    }

    #[test]
    fn build_root_default_threads_are_nonzero() {
        let args = parse_args(&[
            "final".into(),
            "out".into(),
            "tok".into(),
            "registry".into(),
            "file.jsonl".into(),
        ])
        .unwrap();
        assert_eq!(args.threads, 4);
    }
}
