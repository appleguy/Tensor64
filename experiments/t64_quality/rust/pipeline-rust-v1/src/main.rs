use rayon::prelude::*;
use regex::Regex;
use serde_json::{Map, Value, json};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::LazyLock;
use xxhash_rust::xxh64::xxh64;

mod build_root;
mod dispatch;
mod locked_eval;
mod python_unicode_14_word_ranges;

const NPERM: usize = 112;
const BANDS: usize = 14;
const PRIME: u64 = (1_u64 << 31) - 1;

static R_WORD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[A-Za-zÀ-ɏ']+").unwrap());
static R_LATEX: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\\[a-zA-Z]{2,}").unwrap());
static R_DOLLAR_MATH: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\$[^$\n]{1,120}[\\^_=+][^$\n]{0,120}\$").unwrap());
static R_PAREN_MATH: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\\\(|\\\[|\\begin\{").unwrap());
static R_MATHSYM: LazyLock<Regex> =
    LazyLock::new(|| Regex::new("[∑∫√∞≤≥≠≈±×÷∂∇πθΔ∈∀∃⊂∩∪⇒]").unwrap());
static R_ARITH: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\d[\d,.]*\s*[+×÷*=^−]\s*\(?\d|\d\s+[-/]\s+\d+\s*=").unwrap());
static R_ALGEQ: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?:^|[^\w.])([a-zA-Z]\s*=\s*[-+(]?\s*[\da-zA-Z(])").unwrap());
static R_FUNC: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\b[fgh]\s*\(\s*[a-z0-9]\s*\)\s*=").unwrap());
static R_CODE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\bdef \w+\(|\bimport \w+|#include|\bfunction\s*\(|\breturn\b.*;|\bvar \w+ ?=|=>|\bpublic (?:static|class)|\bSELECT .* FROM\b|\bprintf?\(|\bconsole\.log|System\.out|</?\w+>").unwrap()
});
static R_HTML: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"</?[a-zA-Z][a-zA-Z0-9]*(?:\s[^<>]{0,80})?/?>").unwrap());
static R_BRACE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[{}]").unwrap());
static R_CODEKW: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:javascript|python|java|c\+\+|php|sql|html|css|json|xml|api|algorithm|compiler|debug|syntax|variable|array|boolean|integer|string|loop|function|source code|software developer|programming)\b").unwrap()
});
static R_FENCE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?m)```|~~~|^\s{4,}\S.*[;{}]\s*$").unwrap());
static MATH_WORDS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
    r"(?i)\b(?:equations?|theorems?|lemmas?|corollar(?:y|ies)|polynomials?|integrals?|derivatives?|algebra(?:ic)?|calculus|",
    r"trigonometr(?:y|ic)|geometr(?:y|ic|ical)|matrix|matrices|logarithms?|quadratic|exponents?|exponential|hypotenuse|",
    r"coefficients?|x-axis|y-axis|sine|cosine|factorial|fractions?|numerator|denominator|arithmetic|",
    r"mathematic(?:s|al|ally)|math|maths|multiplication|divisible|divisor|prime numbers?|integers?|rational numbers?|",
    r"inequalit(?:y|ies)|perimeter|circumference|axioms?|summation|scalar|eigen\w*|differentiat\w+|",
    r"standard deviation|asymptot\w+)\b"
)).unwrap()
});
static MATH_STRICT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
    r"(?i)\b(?:equations?|theorems?|lemmas?|polynomials?|integrals?|algebra(?:ic)?|calculus|trigonometr(?:y|ic)|",
    r"logarithms?|quadratic|hypotenuse|coefficients?|x-axis|y-axis|numerator|denominator|factorial|",
    r"mathematic(?:s|al|ally)|math|maths|multiplication|divisible|divisor|prime numbers?|rational numbers?|",
    r"real numbers?|inequalit(?:y|ies)|eigen\w*|differentiat\w+|summation|solve for|",
    r"find the (?:value|sum|product|area|volume|perimeter|derivative|slope)|",
    r"word problems?|geometr(?:y|ic)|arithmetic)\b"
)).unwrap()
});

const EN_SW: &[&str] = &[
    "the", "of", "and", "to", "a", "in", "is", "that", "for", "it", "as", "was", "with", "be",
    "by", "on", "not", "he", "this", "are", "or", "his", "from", "at", "which", "but", "have",
    "an", "had", "they", "you", "were", "their", "we", "can", "all",
];
const FOR_SW: &[&str] = &[
    "der", "die", "das", "und", "ist", "nicht", "ein", "eine", "mit", "von", "zu", "den", "im",
    "für", "auf", "le", "la", "les", "et", "est", "un", "une", "des", "du", "que", "pour", "dans",
    "qui", "el", "los", "las", "y", "es", "una", "por", "con", "para", "se", "della", "di", "il",
    "che", "per", "è", "nel", "sono", "não", "uma", "com", "dos", "das", "em", "os", "een", "het",
    "van", "dat", "niet", "op", "te", "zijn", "voor",
];

pub(crate) fn py_space(ch: char) -> bool {
    ch.is_whitespace() || ('\u{001c}'..='\u{001f}').contains(&ch)
}

fn py_word_char(ch: char) -> bool {
    let cp = ch as u32;
    python_unicode_14_word_ranges::PYTHON_WORD_RANGES
        .binary_search_by(|(start, end)| {
            if cp < *start {
                std::cmp::Ordering::Greater
            } else if cp > *end {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

fn words(text: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut word = String::new();
    for ch in text.chars() {
        if py_word_char(ch) {
            word.push(ch);
        } else if !word.is_empty() {
            words.push(std::mem::take(&mut word));
        }
    }
    if !word.is_empty() {
        words.push(word);
    }
    words
}

fn g2_signature(text: &str, a: &[u64], b: &[u64]) -> [u64; BANDS] {
    let lower = text.to_lowercase();
    let mut w = words(&lower);
    if w.len() < 5 {
        if w.is_empty() {
            w = vec!["\0empty".to_string(); 5];
        } else {
            w.extend((0..(5 - w.len())).map(|_| "\0pad".to_string()));
        }
    }
    let mut mins = [u64::MAX; NPERM];
    for i in 0..=w.len() - 5 {
        let mut shingle = String::new();
        for (j, word) in w[i..i + 5].iter().enumerate() {
            if j != 0 {
                shingle.push(' ');
            }
            shingle.push_str(word);
        }
        let h = (xxh64(shingle.as_bytes(), 0) & 0x7fff_ffff) % PRIME;
        for p in 0..NPERM {
            let value = (h * a[p] + b[p]) % PRIME;
            mins[p] = mins[p].min(value);
        }
    }
    let mut sig = [0_u64; BANDS];
    for band in 0..BANDS {
        let mut raw = [0_u8; 8 * 8];
        for (i, value) in mins[band * 8..band * 8 + 8].iter().enumerate() {
            raw[i * 8..i * 8 + 8].copy_from_slice(&value.to_le_bytes());
        }
        sig[band] = xxh64(&raw, 0);
    }
    sig
}

fn norm_hash(text: &str) -> u64 {
    let lower = text.to_lowercase();
    let mut normalized = String::with_capacity(lower.len());
    let mut in_space = false;
    for ch in lower.chars() {
        if py_space(ch) {
            if !in_space {
                normalized.push(' ');
            }
            in_space = true;
        } else {
            normalized.push(ch);
            in_space = false;
        }
    }
    let trimmed = normalized.trim_matches(py_space);
    xxh64(trimmed.as_bytes(), 0)
}

fn run_g2(args: &[String]) -> Result<(), String> {
    if args.len() != 5 && args.len() != 6 {
        return Err(
            "g2-pass-a <threads> <coefficients.json> <input.jsonl> <output-prefix> [limit-rows]"
                .into(),
        );
    }
    let threads: usize = args[1]
        .parse()
        .map_err(|e| format!("bad thread count: {e}"))?;
    let coeff: Value = serde_json::from_reader(File::open(&args[2]).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let vals = |key: &str| -> Result<Vec<u64>, String> {
        coeff[key]
            .as_array()
            .ok_or_else(|| format!("missing {key}"))?
            .iter()
            .map(|v| {
                v.as_u64()
                    .ok_or_else(|| format!("bad coefficient in {key}"))
            })
            .collect()
    };
    let a = vals("a")?;
    let b = vals("b")?;
    if a.len() != NPERM || b.len() != NPERM {
        return Err("expected 112 A and B coefficients".into());
    }
    let max_rows: u64 = if args.len() == 6 {
        args[5].parse().map_err(|e| format!("bad row limit: {e}"))?
    } else {
        0
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|e| e.to_string())?;
    let input = File::open(&args[3]).map_err(|e| e.to_string())?;
    let mut reader = BufReader::new(input);
    let mut sig_file =
        BufWriter::new(File::create(format!("{}.sig.bin", args[4])).map_err(|e| e.to_string())?);
    let mut ex_file =
        BufWriter::new(File::create(format!("{}.ex.bin", args[4])).map_err(|e| e.to_string())?);
    let mut off_file =
        BufWriter::new(File::create(format!("{}.off.bin", args[4])).map_err(|e| e.to_string())?);
    let mut offset = 0_u64;
    let mut rows = 0_u64;
    loop {
        let mut batch: Vec<(u64, String)> = Vec::with_capacity(4096);
        for _ in 0..4096 {
            if max_rows != 0 && rows + batch.len() as u64 >= max_rows {
                break;
            }
            let start = offset;
            let mut line = String::new();
            let count = reader.read_line(&mut line).map_err(|e| e.to_string())?;
            if count == 0 {
                break;
            }
            offset += count as u64;
            batch.push((start, line));
        }
        if batch.is_empty() {
            break;
        }
        let computed: Vec<(u64, [u64; BANDS], u64)> = pool.install(|| {
            batch
                .par_iter()
                .map(|(pos, line)| {
                    let record: Value = serde_json::from_str(line).expect("invalid JSONL input");
                    let text = record["text"].as_str().expect("missing text field");
                    (*pos, g2_signature(text, &a, &b), norm_hash(text))
                })
                .collect()
        });
        for (pos, sig, exact) in computed {
            for value in sig {
                sig_file
                    .write_all(&value.to_le_bytes())
                    .map_err(|e| e.to_string())?;
            }
            ex_file
                .write_all(&exact.to_le_bytes())
                .map_err(|e| e.to_string())?;
            off_file
                .write_all(&pos.to_le_bytes())
                .map_err(|e| e.to_string())?;
            rows += 1;
        }
    }
    sig_file.flush().map_err(|e| e.to_string())?;
    ex_file.flush().map_err(|e| e.to_string())?;
    off_file.flush().map_err(|e| e.to_string())?;
    eprintln!("G2_PASS_A rows={rows} bytes={offset} threads={threads}");
    Ok(())
}

fn count(re: &Regex, text: &str) -> u64 {
    re.find_iter(text).count() as u64
}

fn features(text: &str) -> Value {
    let chars = text.chars().count().max(1);
    let word_list: Vec<String> = R_WORD
        .find_iter(text)
        .map(|m| m.as_str().to_lowercase())
        .collect();
    let words = word_list.len().max(1);
    let alpha_chars: Vec<char> = text.chars().filter(|c| c.is_alphabetic()).collect();
    let alpha = alpha_chars.len();
    let nonlatin = alpha_chars.iter().filter(|c| **c as u32 > 0x24f).count();
    let nonascii = alpha_chars.iter().filter(|c| **c as u32 > 0x7f).count();
    let en = word_list
        .iter()
        .filter(|w| EN_SW.contains(&w.as_str()))
        .count();
    let fo = word_list
        .iter()
        .filter(|w| FOR_SW.contains(&w.as_str()))
        .count();
    let latex = count(&R_LATEX, text) + count(&R_DOLLAR_MATH, text) + count(&R_PAREN_MATH, text);
    let mathsym = count(&R_MATHSYM, text);
    let arith = count(&R_ARITH, text) + count(&R_ALGEQ, text) + count(&R_FUNC, text);
    let mw = count(&MATH_WORDS, text);
    let ms = count(&MATH_STRICT, text);
    let code = count(&R_CODE, text);
    let html = count(&R_HTML, text);
    let brace = count(&R_BRACE, text);
    let codekw = count(&R_CODEKW, text);
    let fence = count(&R_FENCE, text);
    let kw = words as f64 / 1000.0;
    json!({
        "chars": chars, "alpha": alpha, "words": word_list.len(),
        "nonlatin": nonlatin as f64 / alpha.max(1) as f64,
        "nonascii": nonascii as f64 / alpha.max(1) as f64,
        "en": en as f64 / words as f64, "fo": fo as f64 / words as f64,
        "latex": latex, "mathsym": mathsym, "arith": arith, "mathwords": mw, "mathstrict": ms,
        "mathwords_k": mw as f64 / kw, "mathstrict_k": ms as f64 / kw,
        "arith_k": arith as f64 / kw, "latex_k": latex as f64 / kw,
        "code": code, "html": html, "brace": brace, "brace_k": brace as f64 / (chars as f64 / 1000.0),
        "codekw": codekw, "codekw_k": codekw as f64 / kw, "fence": fence
    })
}

fn run_features() -> Result<(), String> {
    let stdin = io::stdin();
    let mut stdout = BufWriter::new(io::stdout().lock());
    for line in stdin.lock().lines() {
        let line = line.map_err(|e| e.to_string())?;
        let value: Value = serde_json::from_str(&line).map_err(|e| e.to_string())?;
        let text = if let Some(s) = value.as_str() {
            s
        } else {
            value["text"]
                .as_str()
                .ok_or("expected a string or {text:string}")?
        };
        serde_json::to_writer(&mut stdout, &features(text)).map_err(|e| e.to_string())?;
        stdout.write_all(b"\n").map_err(|e| e.to_string())?;
        stdout.flush().map_err(|e| e.to_string())?;
    }
    stdout.flush().map_err(|e| e.to_string())?;
    Ok(())
}

fn shingle_jaccard_counts(a: &str, b: &str) -> (usize, usize) {
    let lower_a = a.to_lowercase();
    let lower_b = b.to_lowercase();
    let words_a: Vec<&str> = lower_a
        .split(|ch: char| !py_word_char(ch))
        .filter(|w| !w.is_empty())
        .collect();
    let words_b: Vec<&str> = lower_b
        .split(|ch: char| !py_word_char(ch))
        .filter(|w| !w.is_empty())
        .collect();
    let mut shingles_a: HashSet<&[&str]> = HashSet::with_capacity(words_a.len().max(1));
    let mut shingles_b: HashSet<&[&str]> = HashSet::with_capacity(words_b.len().max(1));
    if words_a.len() >= 5 {
        shingles_a.extend(words_a.windows(5));
    } else {
        shingles_a.insert(words_a.as_slice());
    }
    if words_b.len() >= 5 {
        shingles_b.extend(words_b.windows(5));
    } else {
        shingles_b.insert(words_b.as_slice());
    }
    let intersection = shingles_a.intersection(&shingles_b).count();
    (
        intersection,
        shingles_a.len() + shingles_b.len() - intersection,
    )
}

fn run_verify_shingles() -> Result<(), String> {
    let stdin = io::stdin();
    let mut stdout = BufWriter::new(io::stdout().lock());
    let mut requests = 0_u64;
    let start = std::time::Instant::now();
    for line in stdin.lock().lines() {
        let line = line.map_err(|e| e.to_string())?;
        let value: Value = serde_json::from_str(&line).map_err(|e| e.to_string())?;
        let a = value["a"].as_str().ok_or("missing text a")?;
        let b = value["b"].as_str().ok_or("missing text b")?;
        let (intersection, union) = shingle_jaccard_counts(a, b);
        serde_json::to_writer(
            &mut stdout,
            &json!({"intersection": intersection, "union": union}),
        )
        .map_err(|e| e.to_string())?;
        stdout.write_all(b"\n").map_err(|e| e.to_string())?;
        stdout.flush().map_err(|e| e.to_string())?;
        requests += 1;
    }
    eprintln!(
        "VERIFY_SHINGLES requests={requests} process_seconds={:.3}",
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

fn run_verify_batch(args: &[String]) -> Result<(), String> {
    let threads: usize = args
        .first()
        .map(|t| t.parse::<usize>().map_err(|e| e.to_string()))
        .transpose()?
        .unwrap_or(4)
        .max(1);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|e| e.to_string())?;
    let stdin = io::stdin();
    let mut stdout = BufWriter::new(io::stdout().lock());
    for line in stdin.lock().lines() {
        let line = line.map_err(|e| e.to_string())?;
        let value: Value = serde_json::from_str(&line).map_err(|e| e.to_string())?;
        let pairs = value["pairs"].as_array().ok_or("missing pairs")?;
        let texts: Vec<(&str, &str)> = pairs
            .iter()
            .map(|p| {
                Ok((
                    p[0].as_str().ok_or("pair text a must be a string")?,
                    p[1].as_str().ok_or("pair text b must be a string")?,
                ))
            })
            .collect::<Result<_, &str>>()?;
        let counts: Vec<[usize; 2]> = pool.install(|| {
            texts
                .par_iter()
                .map(|(a, b)| {
                    let (intersection, union) = shingle_jaccard_counts(a, b);
                    [intersection, union]
                })
                .collect()
        });
        serde_json::to_writer(&mut stdout, &json!({"counts": counts}))
            .map_err(|e| e.to_string())?;
        stdout.write_all(b"\n").map_err(|e| e.to_string())?;
        stdout.flush().map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn run_write_pass_c() -> Result<(), String> {
    let stdin = io::stdin();
    let mut stdout = BufWriter::new(io::stdout().lock());
    for line in stdin.lock().lines() {
        let line = line.map_err(|e| e.to_string())?;
        let request: Value = serde_json::from_str(&line).map_err(|e| e.to_string())?;
        let src = request["src"].as_str().ok_or("missing src")?;
        let dst = request["dst"].as_str().ok_or("missing dst")?;
        let name = request["name"].as_str().ok_or("missing name")?;
        let limit: usize = request["limit_rows"].as_u64().unwrap_or(0) as usize;
        let base = request["base"].as_u64().ok_or("missing base")? as usize;
        let keep: Vec<bool> = request["keep"]
            .as_array()
            .ok_or("missing keep")?
            .iter()
            .map(|v| v.as_bool().ok_or("keep values must be boolean"))
            .collect::<Result<_, _>>()?;
        let mut canon = HashMap::<usize, u64>::new();
        for item in request["canon"].as_array().ok_or("missing canon")? {
            let pair = item
                .as_array()
                .ok_or("canon entry must be [local_pos, cluster]")?;
            if pair.len() != 2 {
                return Err("canon entry must be [local_pos, cluster]".into());
            }
            canon.insert(
                pair[0].as_u64().ok_or("bad canon local_pos")? as usize,
                pair[1].as_u64().ok_or("bad canon cluster")?,
            );
        }
        let source_path = Path::new(src).join(name);
        let target_path = Path::new(dst).join(name);
        let mut input = BufReader::with_capacity(
            1 << 20,
            File::open(&source_path).map_err(|e| e.to_string())?,
        );
        let mut output = BufWriter::with_capacity(
            1 << 20,
            File::create(&target_path).map_err(|e| e.to_string())?,
        );
        let mut kept = 0_u64;
        let mut dropped = 0_u64;
        let mut chars = 0_u64;
        let mut index = 0_usize;
        let mut raw = Vec::new();
        loop {
            raw.clear();
            if input
                .read_until(b'\n', &mut raw)
                .map_err(|e| e.to_string())?
                == 0
            {
                break;
            }
            if limit > 0 && index >= limit {
                break;
            }
            let Some(keep_row) = keep.get(index) else {
                return Err(format!("keep mask shorter than input rows in {name}"));
            };
            if !keep_row {
                dropped += 1;
                index += 1;
                continue;
            }
            let record: Value = serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
            let text = record["text"]
                .as_str()
                .ok_or("missing text in pass-C input")?;
            let mut row = Map::new();
            row.insert("text".into(), Value::String(text.to_owned()));
            row.insert(
                "id".into(),
                record
                    .get("id")
                    .cloned()
                    .ok_or("missing id in pass-C input")?,
            );
            row.insert(
                "source_group".into(),
                record
                    .get("source_group")
                    .cloned()
                    .ok_or("missing source_group in pass-C input")?,
            );
            row.insert(
                "meta".into(),
                record
                    .get("meta")
                    .cloned()
                    .unwrap_or_else(|| Value::Object(Map::new())),
            );
            let global_pos = base + index;
            row.insert("pos".into(), Value::from(global_pos as u64));
            row.insert(
                "cluster".into(),
                Value::from(canon.get(&global_pos).copied().unwrap_or(0)),
            );
            let mut encoded = String::new();
            build_root::dump(&Value::Object(row), &mut encoded, false, None, false, 0);
            encoded.push('\n');
            build_root::write_text(&mut output, &encoded)?;
            kept += 1;
            chars += text.chars().count() as u64;
            index += 1;
        }
        output.flush().map_err(|e| e.to_string())?;
        serde_json::to_writer(
            &mut stdout,
            &json!({"name": name, "kept": kept, "dropped": dropped, "chars": chars}),
        )
        .map_err(|e| e.to_string())?;
        stdout.write_all(b"\n").map_err(|e| e.to_string())?;
        stdout.flush().map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn read_i64_le(path: &str) -> Result<Vec<i64>, String> {
    let mut raw = Vec::new();
    File::open(path)
        .map_err(|e| e.to_string())?
        .read_to_end(&mut raw)
        .map_err(|e| e.to_string())?;
    if raw.len() % 8 != 0 {
        return Err(format!("{} length is not a multiple of 8", path));
    }
    Ok(raw
        .chunks_exact(8)
        .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
        .collect())
}

fn token_key(a: u16, b: u16, c: u16) -> u64 {
    ((a as u64) << 26) | ((b as u64) << 13) | c as u64
}

pub(crate) struct LockedScan {
    pub hits: Vec<usize>,
    pub occ: u64,
    pub cross: u64,
    pub scanned_tokens: usize,
}

#[derive(Default)]
struct LockedChunkScan {
    hits: HashSet<usize>,
    occ: u64,
    cross: u64,
}

fn scan_locked_chunk(
    tokens: &[u16],
    lo: usize,
    candidate_limit: usize,
    starts: &[i64],
    lengths: &[i64],
    bytok: &HashMap<u64, Vec<Vec<u16>>>,
) -> LockedChunkScan {
    let mut result = LockedChunkScan::default();
    let candidate_limit = candidate_limit.min(tokens.len().saturating_sub(2));
    for c in 0..candidate_limit {
        let key = token_key(tokens[c], tokens[c + 1], tokens[c + 2]);
        let Some(needles) = bytok.get(&key) else {
            continue;
        };
        let at = lo + c;
        let i = starts
            .partition_point(|s| *s <= at as i64)
            .saturating_sub(1);
        let doc = if starts.is_empty() {
            0
        } else {
            i.min(starts.len() - 1)
        };
        let doc_end = starts
            .get(doc)
            .copied()
            .unwrap_or(0)
            .saturating_add(lengths.get(doc).copied().unwrap_or(0));
        for needle in needles {
            if c + needle.len() <= tokens.len() && tokens[c..c + needle.len()] == needle[..] {
                if at as i64 + needle.len() as i64 > doc_end {
                    result.cross += 1;
                } else {
                    result.occ += 1;
                    result.hits.insert(doc);
                }
            }
        }
    }
    result
}

pub(crate) fn scan_locked_data(
    threads: usize,
    token_path: &Path,
    starts: &[i64],
    lengths: &[i64],
    needle_values: Vec<Vec<u16>>,
    chunk: usize,
) -> Result<LockedScan, String> {
    if starts.len() != lengths.len() {
        return Err("span start/length arrays differ".into());
    }
    if chunk == 0 {
        return Err("chunk size must be positive".into());
    }
    let mut bytok: HashMap<u64, Vec<Vec<u16>>> = HashMap::new();
    let mut max_needle_len = 0_usize;
    for needle in needle_values {
        if needle.len() >= 3 {
            max_needle_len = max_needle_len.max(needle.len());
            bytok
                .entry(token_key(needle[0], needle[1], needle[2]))
                .or_default()
                .push(needle);
        }
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .build()
        .map_err(|e| e.to_string())?;
    let token_bytes = std::fs::metadata(token_path)
        .map_err(|e| e.to_string())?
        .len();
    if token_bytes % 2 != 0 {
        return Err("token file size must be even".into());
    }
    let n = (token_bytes / 2) as usize;
    let overlap = max_needle_len.saturating_sub(1);
    let candidate_starts = n.saturating_sub(2);
    let chunk_starts: Vec<usize> = (0..candidate_starts.div_ceil(chunk))
        .map(|index| index * chunk)
        .collect();
    use std::io::{Seek, SeekFrom};
    let chunk_results: Vec<Result<LockedChunkScan, String>> = pool.install(|| {
        chunk_starts
            .par_iter()
            .map(|&lo| {
                let candidate_limit = chunk.min(candidate_starts - lo);
                let hi = n.min(lo.saturating_add(candidate_limit).saturating_add(overlap));
                let raw_len = hi
                    .saturating_sub(lo)
                    .checked_mul(2)
                    .ok_or("locked-eval chunk byte length overflow")?;
                let byte_offset = lo
                    .checked_mul(2)
                    .ok_or("locked-eval chunk byte offset overflow")?;
                let mut token_file = File::open(token_path).map_err(|e| e.to_string())?;
                token_file
                    .seek(SeekFrom::Start(byte_offset as u64))
                    .map_err(|e| e.to_string())?;
                let mut raw = vec![0_u8; raw_len];
                token_file.read_exact(&mut raw).map_err(|e| e.to_string())?;
                let tokens: Vec<u16> = raw
                    .chunks_exact(2)
                    .map(|b| u16::from_le_bytes([b[0], b[1]]))
                    .collect();
                Ok(scan_locked_chunk(
                    &tokens,
                    lo,
                    candidate_limit,
                    starts,
                    lengths,
                    &bytok,
                ))
            })
            .collect()
    });
    let mut hits = HashSet::<usize>::new();
    let mut occ = 0_u64;
    let mut cross = 0_u64;
    for result in chunk_results {
        let result = result?;
        hits.extend(result.hits);
        occ += result.occ;
        cross += result.cross;
    }
    let mut hits: Vec<usize> = hits.into_iter().collect();
    hits.sort_unstable();
    Ok(LockedScan {
        hits,
        occ,
        cross,
        scanned_tokens: n,
    })
}

fn run_locked(args: &[String]) -> Result<(), String> {
    if args.len() != 8 {
        return Err("scan-locked <threads> <tokens.bin> <starts.i64> <lengths.i64> <needles.json> <chunk> <result.json>".into());
    }
    let threads: usize = args[1]
        .parse()
        .map_err(|e| format!("bad thread count: {e}"))?;
    let chunk: usize = args[6]
        .parse()
        .map_err(|e| format!("bad chunk size: {e}"))?;
    let starts = read_i64_le(&args[3])?;
    let lengths = read_i64_le(&args[4])?;
    if starts.len() != lengths.len() {
        return Err("span start/length arrays differ".into());
    }
    let needle_values: Vec<Vec<u16>> =
        serde_json::from_reader(File::open(&args[5]).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    let scan = scan_locked_data(
        threads,
        Path::new(&args[2]),
        &starts,
        &lengths,
        needle_values,
        chunk,
    )?;
    let result = json!({"hits": scan.hits, "occ": scan.occ, "cross": scan.cross, "scanned_tokens": scan.scanned_tokens});
    let mut out = BufWriter::new(File::create(Path::new(&args[7])).map_err(|e| e.to_string())?);
    serde_json::to_writer(&mut out, &result).map_err(|e| e.to_string())?;
    out.write_all(b"\n").map_err(|e| e.to_string())?;
    out.flush().map_err(|e| e.to_string())?;
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let result = match args.get(1).map(String::as_str) {
        Some("g2-pass-a") => run_g2(&args[1..]),
        Some("features") => run_features(),
        Some("verify-shingles") => run_verify_shingles(),
        Some("verify-batch") => run_verify_batch(&args[2..]),
        Some("write-pass-c") => run_write_pass_c(),
        Some("scan-locked") => run_locked(&args[1..]),
        Some("build-root") => build_root::run(&args[2..]),
        Some("dedup") => dispatch::run_driver("g2_dedup_rust_v1.py", &args[2..]),
        Some("locked-eval") => locked_eval::run(&args[2..]),
        Some("version") => {
            println!(
                "rustc={} package={}",
                option_env!("RUSTC_VERSION").unwrap_or("record with rustc --version"),
                env!("CARGO_PKG_VERSION")
            );
            Ok(())
        }
        _ => Err("usage: t64-pipeline-rust-v1 {build-root|dedup|locked-eval|scan-locked|g2-pass-a|features|version} ...".into()),
    };
    if let Err(e) = result {
        eprintln!("ERROR: {e}");
        std::process::exit(2);
    }
}

#[cfg(test)]
mod tests {
    use super::{scan_locked_chunk, scan_locked_data, token_key, words};
    use std::collections::HashMap;
    use std::path::Path;

    #[test]
    fn word_boundaries_match_python_unicode_14() {
        let newer_numeric = char::from_u32(0x1411b).unwrap();
        assert_eq!(words(&format!("a{newer_numeric}b_٣")), ["a", "b_٣"]);
    }

    #[test]
    fn locked_scan_chunks_preserve_boundary_matches_and_doc_counts() {
        let tokens = [10_u16, 11, 12, 13, 14, 15, 16, 17, 18];
        let needles = [vec![10, 11, 12, 13], vec![13, 14, 15, 16], vec![16, 17, 18]];
        let mut bytok = HashMap::<u64, Vec<Vec<u16>>>::new();
        for needle in needles {
            bytok
                .entry(token_key(needle[0], needle[1], needle[2]))
                .or_default()
                .push(needle);
        }

        let whole_doc_start = [0_i64];
        let whole_doc_len = [tokens.len() as i64];
        let first = scan_locked_chunk(&tokens[..7], 0, 4, &whole_doc_start, &whole_doc_len, &bytok);
        let second =
            scan_locked_chunk(&tokens[4..], 4, 3, &whole_doc_start, &whole_doc_len, &bytok);
        assert_eq!((first.occ, first.cross), (2, 0));
        assert_eq!((second.occ, second.cross), (1, 0));

        let doc_starts = [0_i64, 6];
        let doc_lengths = [6_i64, 3];
        let first = scan_locked_chunk(&tokens[..7], 0, 4, &doc_starts, &doc_lengths, &bytok);
        let second = scan_locked_chunk(&tokens[4..], 4, 3, &doc_starts, &doc_lengths, &bytok);
        assert_eq!((first.occ, first.cross), (1, 1));
        assert_eq!(first.hits, HashSet::from([0]));
        assert_eq!((second.occ, second.cross), (1, 0));
        assert_eq!(second.hits, HashSet::from([1]));
    }

    #[test]
    fn locked_scan_rejects_zero_chunk_size() {
        let result = scan_locked_data(1, Path::new("missing-token-file"), &[], &[], vec![], 0);
        assert_eq!(result.err().unwrap(), "chunk size must be positive");
    }
}
