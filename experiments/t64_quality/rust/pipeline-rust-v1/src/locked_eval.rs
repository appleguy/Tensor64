//! Native locked-evaluation scan and root finalization. Python remains the oracle.

use crate::{build_root, scan_locked_data};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;
use tokenizers::Tokenizer;

const EXPECTED_EVAL_SHA: &str = "d13b3b5386e5444fdeba8918d9dfb0121d684ea7eeec1b147d28705dd798fde5";
const EXPECTED_TOK_SHA: &str = "1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66";
const META_SIZE: u64 = 40;
const HOLDOUT_OFFSET: u64 = 31;

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

fn npy_header(file: &mut File) -> Result<(String, u64), String> {
    let mut prefix = [0_u8; 8];
    file.read_exact(&mut prefix).map_err(err)?;
    if &prefix[..6] != b"\x93NUMPY" {
        return Err("invalid NumPy file magic".into());
    }
    let header_len = match prefix[6] {
        1 => {
            let mut n = [0_u8; 2];
            file.read_exact(&mut n).map_err(err)?;
            u16::from_le_bytes(n) as u64
        }
        2 | 3 => {
            let mut n = [0_u8; 4];
            file.read_exact(&mut n).map_err(err)?;
            u32::from_le_bytes(n) as u64
        }
        version => return Err(format!("unsupported NumPy format version {version}")),
    };
    if header_len > 1 << 20 {
        return Err("NumPy header is unreasonably large".into());
    }
    let mut bytes = vec![0_u8; header_len as usize];
    file.read_exact(&mut bytes).map_err(err)?;
    let header = String::from_utf8(bytes).map_err(err)?;
    let offset = file.stream_position().map_err(err)?;
    Ok((header, offset))
}

fn npy_len(header: &str) -> Result<usize, String> {
    let start = header.find("'shape': (").ok_or("NumPy shape missing")? + "'shape': (".len();
    let tail = &header[start..];
    let end = tail.find(')').ok_or("NumPy shape malformed")?;
    tail[..end]
        .split(',')
        .next()
        .ok_or("NumPy shape empty")?
        .trim()
        .parse()
        .map_err(err)
}

fn read_i64_npy(path: &Path) -> Result<Vec<i64>, String> {
    let mut file = File::open(path).map_err(err)?;
    let (header, offset) = npy_header(&mut file)?;
    if !header.contains("'<i8'") {
        return Err(format!(
            "{} is not a little-endian int64 NumPy array",
            path.display()
        ));
    }
    let n = npy_len(&header)?;
    let expected = offset
        .checked_add((n as u64).checked_mul(8).ok_or("NumPy length overflow")?)
        .ok_or("NumPy length overflow")?;
    if file.metadata().map_err(err)?.len() != expected {
        return Err(format!("{} shape does not match file size", path.display()));
    }
    let mut values = Vec::with_capacity(n);
    let mut bytes = vec![0_u8; 1 << 20];
    let mut left = n;
    while left > 0 {
        let count = left.min(bytes.len() / 8);
        file.read_exact(&mut bytes[..count * 8]).map_err(err)?;
        values.extend(
            bytes[..count * 8]
                .chunks_exact(8)
                .map(|b| i64::from_le_bytes(b.try_into().unwrap())),
        );
        left -= count;
    }
    Ok(values)
}

fn fixture_items(path: &Path) -> Result<Vec<Value>, String> {
    let bytes = fs::read(path).map_err(err)?;
    let canonical = String::from_utf8(bytes).map_err(err)?.replace("\r\n", "\n");
    let digest = format!("{:x}", Sha256::digest(canonical.as_bytes()));
    if digest != EXPECTED_EVAL_SHA {
        return Err("locked English/facts fixture missing or mutated".into());
    }
    let items: Vec<Value> = canonical
        .lines()
        .filter(|line| !line.is_empty())
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()
        .map_err(err)?;
    if items.len() != 48 {
        return Err("expected 48 locked evaluation prompts".into());
    }
    let mut ids = HashSet::new();
    for item in &items {
        let id = item["id"].as_str().ok_or("fixture prompt id missing")?;
        if !ids.insert(id.to_owned()) {
            return Err("duplicate locked evaluation prompt id".into());
        }
        if item["training_admission"] != false
            || item["max_new_tokens"] != 128
            || item["frozen"] != true
            || item["source_split"] != "locked_test"
        {
            return Err("unexpected evaluation fixture admission or length".into());
        }
    }
    Ok(items)
}

fn encode_needles(tok: &Tokenizer, items: &[Value]) -> Result<Vec<Vec<u16>>, String> {
    let mut seen = HashSet::<Vec<u16>>::new();
    let mut needles = Vec::new();
    for item in items {
        let prompt = item["prompt"].as_str().ok_or("fixture prompt missing")?;
        let forms = [
            prompt.to_owned(),
            format!(" {prompt}"),
            format!("User: {prompt}\nAssistant:"),
            format!("\nUser: {prompt}\nAssistant:"),
            format!("User: {prompt}"),
            format!("\nUser: {prompt}"),
        ];
        for text in forms {
            let ids = tok.encode(text, false).map_err(err)?.get_ids().to_vec();
            if ids.len() < 3 || ids.len() > 512 || ids.iter().any(|id| *id >= 8192) {
                return Err("unusable frozen prompt token pattern".into());
            }
            let ids: Vec<u16> = ids.into_iter().map(|id| id as u16).collect();
            if seen.insert(ids.clone()) {
                needles.push(ids);
            }
        }
    }
    Ok(needles)
}

fn hit_sha_values(root: &Path, family: &str, hits: &[usize]) -> Result<Vec<String>, String> {
    let path = root.join(format!("{family}.doc_spans.sha256.bin"));
    if !path.exists() {
        return Ok(Vec::new());
    }
    let mut file = File::open(path).map_err(err)?;
    let mut unique = HashSet::new();
    for &ordinal in hits {
        file.seek(SeekFrom::Start(
            (ordinal as u64)
                .checked_mul(32)
                .ok_or("SHA index overflow")?,
        ))
        .map_err(err)?;
        let mut raw = [0_u8; 32];
        file.read_exact(&mut raw).map_err(err)?;
        unique.insert(build_root::hex(&raw));
    }
    let mut values: Vec<String> = unique.into_iter().collect();
    values.sort();
    Ok(values)
}

fn write_json(path: &Path, value: &Value, indent: Option<usize>, sort: bool) -> Result<(), String> {
    let mut text = String::new();
    build_root::dump(value, &mut text, true, indent, sort, 0);
    let mut file = File::create(path).map_err(err)?;
    build_root::write_text(&mut file, &text)?;
    file.flush().map_err(err)
}

fn finalize_root(
    root: &Path,
    family: &str,
    scan: &crate::LockedScan,
    variants: usize,
    eval_sha: &str,
    tok_sha: &str,
) -> Result<(Value, Vec<String>), String> {
    let metadata_path = root.join(format!("{family}.doc_spans.metadata.npy"));
    let mut metadata = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&metadata_path)
        .map_err(err)?;
    let (header, data_offset) = npy_header(&mut metadata)?;
    let docs = npy_len(&header)?;
    if !header.contains("'holdout_flag', '|u1'") {
        return Err("metadata NumPy dtype has no holdout_flag u1 field".into());
    }
    if metadata.metadata().map_err(err)?.len() != data_offset + docs as u64 * META_SIZE {
        return Err("metadata NumPy shape/record size mismatch".into());
    }
    let mut train = 0_u64;
    let mut val = 0_u64;
    for &ordinal in &scan.hits {
        if ordinal >= docs {
            return Err(format!(
                "scan hit document ordinal {ordinal} is out of range"
            ));
        }
        let position = data_offset + ordinal as u64 * META_SIZE + HOLDOUT_OFFSET;
        metadata.seek(SeekFrom::Start(position)).map_err(err)?;
        let mut flag = [0_u8; 1];
        metadata.read_exact(&mut flag).map_err(err)?;
        if flag[0] & 1 != 0 {
            val += 1;
        } else {
            train += 1;
        }
        metadata.seek(SeekFrom::Start(position)).map_err(err)?;
        metadata.write_all(&[flag[0] | 2]).map_err(err)?;
    }
    metadata.flush().map_err(err)?;
    let uniq = hit_sha_values(root, family, &scan.hits)?;
    let hits_json = json!({"doc_ordinals": scan.hits, "doc_sha256": uniq});
    write_json(
        &root.join("locked_eval_hits.json"),
        &hits_json,
        Some(1),
        false,
    )?;

    let mut manifest: Value =
        serde_json::from_slice(&fs::read(root.join("build_manifest.json")).map_err(err)?)
            .map_err(err)?;
    if manifest["schema"] != "t64-document-superset-root-v1" {
        return Err("not a superset root".into());
    }
    let exclusion = format!("{:x}", Sha256::digest(uniq.join("\n").as_bytes()));
    let counts = json!({"train": train, "val": val});
    manifest["locked_eval"] = json!({
        "schema": "t64-locked-eval-scan-v1", "exclusion_set_sha256": exclusion,
        "split_hit_counts": counts, "total_hit_count": scan.hits.len(), "scanner": "g2_locked_eval_v1.py",
        "eval_fixture_sha256": eval_sha, "tokenizer_sha256": tok_sha, "prompt_count": 48,
        "unique_encoded_variants": variants, "locked_eval_hit_count": counts,
        "hit_docs_total": scan.hits.len(), "distinct_hit_sha256": uniq.len(),
        "exact_occurrences": scan.occ, "cross_document_ignored": scan.cross, "bit": 1,
        "hits_file": "locked_eval_hits.json", "semantic_or_paraphrase_disjointness_proven": false,
        "result": if scan.hits.is_empty() { "NO_EXACT_TOKEN_SUBSEQUENCE_MATCHES" } else { "HITS_FLAGGED" }
    });
    let mut paths: Vec<PathBuf> = fs::read_dir(root)
        .map_err(err)?
        .map(|entry| entry.map(|e| e.path()).map_err(err))
        .collect::<Result<_, _>>()?;
    paths.sort_by(|a, b| {
        a.file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .cmp(&b.file_name().unwrap_or_default().to_string_lossy())
    });
    let mut files = Map::new();
    for path in paths {
        let name = path
            .file_name()
            .ok_or("root entry has no filename")?
            .to_string_lossy()
            .into_owned();
        if name == "build_manifest.json" {
            continue;
        }
        if !path.is_file() {
            return Err(format!("unexpected non-file root entry {}", path.display()));
        }
        files.insert(name, Value::String(build_root::sha_file(&path)?));
    }
    let groups_sha = files
        .get("groups.tsv")
        .and_then(Value::as_str)
        .ok_or("groups.tsv missing from root")?
        .to_owned();
    manifest["files"] = Value::Object(files);
    manifest["registries"]["source_groups"]["sha256"] = Value::String(groups_sha);
    let tmp = root.join("build_manifest.json.tmp");
    write_json(&tmp, &manifest, Some(1), true)?;
    fs::rename(&tmp, root.join("build_manifest.json")).map_err(err)?;
    Ok((manifest["locked_eval"].clone(), uniq))
}

pub(crate) fn run(args: &[String]) -> Result<(), String> {
    if args.len() < 2 {
        return Err("locked-eval <root> <tokenizer-or-dir> --fixture <path> --scratch <path> [--threads N] [--family NAME] [--chunk N]".into());
    }
    let root = PathBuf::from(&args[0]);
    let mut tokenizer_path = PathBuf::from(&args[1]);
    if tokenizer_path.is_dir() {
        tokenizer_path.push("tokenizer.json");
    }
    let mut fixture = None::<PathBuf>;
    let mut scratch = None::<PathBuf>;
    let mut threads = 1_usize;
    let mut family = "general".to_owned();
    let mut chunk = 1_usize << 22;
    let mut index = 2;
    while index < args.len() {
        let value = args
            .get(index + 1)
            .ok_or("missing value for locked-eval option")?;
        match args[index].as_str() {
            "--fixture" => fixture = Some(PathBuf::from(value)),
            "--scratch" => scratch = Some(PathBuf::from(value)),
            "--threads" => threads = value.parse().map_err(err)?,
            "--family" => family = value.clone(),
            "--chunk" => chunk = value.parse().map_err(err)?,
            other => return Err(format!("unknown locked-eval option {other}")),
        }
        index += 2;
    }
    let fixture = fixture.ok_or("locked-eval requires --fixture")?;
    let scratch = scratch.ok_or("locked-eval requires --scratch")?;
    if !root.is_dir() {
        return Err("locked-eval root does not exist".into());
    }
    fs::create_dir_all(&scratch).map_err(err)?;
    let tokenizer_sha = build_root::sha_file(&tokenizer_path)?;
    if tokenizer_sha != EXPECTED_TOK_SHA {
        return Err("original 8K tokenizer SHA mismatch".into());
    }
    let tok = Tokenizer::from_file(&tokenizer_path).map_err(err)?;
    if tok.get_vocab_size(true) != 8192 || tok.token_to_id("<|endoftext|>") != Some(0) {
        return Err("incorrect frozen tokenizer geometry".into());
    }
    let items = fixture_items(&fixture)?;
    let needles = encode_needles(&tok, &items)?;
    let variants = needles.len();
    let starts = read_i64_npy(&root.join(format!("{family}.doc_spans.start.npy")))?;
    let lengths = read_i64_npy(&root.join(format!("{family}.doc_spans.length.npy")))?;
    let scan_start = Instant::now();
    let scan = scan_locked_data(
        threads,
        &root.join(format!("{family}.bin")),
        &starts,
        &lengths,
        needles,
        chunk,
    )?;
    let scan_seconds = scan_start.elapsed().as_secs_f64();
    let (locked_eval, _) = finalize_root(
        &root,
        &family,
        &scan,
        variants,
        EXPECTED_EVAL_SHA,
        &tokenizer_sha,
    )?;
    let result = json!({"schema":"t64-locked-eval-rust-v1", "tokens":scan.scanned_tokens,
        "documents_hit":scan.hits.len(), "occurrences":scan.occ, "cross_document_ignored":scan.cross,
        "scan_seconds":(scan_seconds * 1000.0).round() / 1000.0, "threads":threads,
        "result":locked_eval["result"]});
    let mut out = String::new();
    build_root::dump(&result, &mut out, false, None, false, 0);
    println!("LOCKED_EVAL_RUST {out}");
    Ok(())
}
