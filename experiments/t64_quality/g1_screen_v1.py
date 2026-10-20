#!/usr/bin/env python3
"""G1 stage A: raw Parquet or normalized JSONL -> policy-screened JSONL (CPU only).

Reuses normalize_quality_sources_v3.prepare/clean and policy_screen_pretrain_v1 (same rules as refined_v3), adds
a persona/refusal marker scan and an optional DCLM edu_int_score>=3 filter. Rows whose text SHA is in --skip-sha
(existing refined_v3 normalized text) are dropped. Output rows include text, id, source_group, sig, n_chars and meta;
one per-file counts JSON is also written. Normalized source-family JSONL uses NAME=normalized_g1_v1 and
carries no edu score; leave --min-edu at its default 0 for those sources. Existing
thresholds are unchanged. Usage: g1_screen_v1.py NAME INPUT OUT_DIR [--skip-sha FILE] [--min-edu 3] [--workers 16]
"""
from __future__ import annotations
import argparse, collections, hashlib, json, multiprocessing as mp, re, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pyarrow.parquet as pq
import xxhash
import policy_screen_pretrain_v1 as PS
from normalize_quality_sources_v3 import prepare, full_hash

# Owner 2026-10-18 13:25: persona/roleplay-style text is NO LONGER excluded (flag only); refusal text stays excluded.
PERSONA = re.compile(r"\b(?:as an ai(?: language model)?|as a language model|i(?:'m| am) an ai\b|my name is (?:claude|chatgpt|assistant)|openai|chatgpt|language model developed|you are a helpful assistant|\[?(?:user|assistant)\]?:\s)", re.I)
REFUSAL = re.compile(r"\b(?:i(?:'m| am) sorry, but i (?:can(?:no|')t|am unable)|i cannot (?:assist|help|fulfill|comply)|i can(?:'|no)t (?:assist|help) with)", re.I)
SCREEN_VARIANT = "persona-flag-v2"
NPERM, BANDS = 112, 14
_rng = np.random.RandomState(1996)
_A = _rng.randint(1, 2**31 - 1, NPERM).astype(np.uint64)
_B = _rng.randint(0, 2**31 - 1, NPERM).astype(np.uint64)
_P = np.uint64((1 << 61) - 1)
WORD = re.compile(r"\w+")

def signature(text: str) -> list[int]:
    w = WORD.findall(text.lower())
    if len(w) < 5: return []
    hs = np.array([xxhash.xxh64_intdigest(" ".join(w[i:i + 5]).encode("utf-8")) & 0x7FFFFFFF for i in range(len(w) - 4)], dtype=np.uint64)
    mins = ((hs[:, None] * _A[None, :] + _B[None, :]) % _P).min(axis=0)
    r = NPERM // BANDS
    return [int(xxhash.xxh64_intdigest(mins[b * r:(b + 1) * r].tobytes())) for b in range(BANDS)]

def work(args):
    name, rows = args
    out, c = [], collections.Counter()
    for i, row in rows:
        c["examined"] += 1
        d = prepare(name, row, i)
        if not d: c["rejected_structure_quality"] += 1; continue
        fields, text, group, meta = d
        if full_hash(text) in SKIP: c["dropped_existing_sha"] += 1; continue
        if ONLY_PERSONA and not PERSONA.search(text): c["skipped_not_persona"] += 1; continue
        rs = PS.reasons(PS.features(text))
        if rs:
            c["policy_excluded"] += 1
            for r in rs: c["reason:" + r] += 1
            continue
        pm = bool(PERSONA.search(text))
        if ONLY_PERSONA and not pm: c["skipped_not_persona"] += 1; continue
        if REFUSAL.search(text): c["refusal_marker"] += 1; continue
        sig = signature(text)
        if not sig: c["too_short_for_sig"] += 1; continue
        c["kept"] += 1
        md = {"shard": SHARD, "row": i, "policy_version": PS.RULE_VERSION, "screen_variant": SCREEN_VARIANT, "persona_marker": pm}
        for k in ("edu_int_score", "edu_score", "fasttext_score", "language_score", "token_length", "audience", "format"):
            if row.get(k) is not None: md[k] = row[k]
        md.update({k: v for k, v in meta.items() if k in (
            "host", "origin_url", "title", "license", "date", "language",
            "collection", "open_type", "source", "source_id", "source_repo",
            "source_revision", "source_path", "rights_note", "year", "word_count",
            "token_count", "language_type") and v is not None})
        out.append(json.dumps({"text": text, "id": f"{name}:{row.get('id') or i}", "source_group": group, "sig": sig, "n_chars": len(text), "meta": md}, ensure_ascii=False))
    return out, c

SKIP = set()
SHARD = ""
ONLY_PERSONA = False
def main():
    global SKIP, SHARD, ONLY_PERSONA
    ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("parquet", type=Path); ap.add_argument("out", type=Path)
    ap.add_argument("--skip-sha", type=Path); ap.add_argument("--min-edu", type=int, default=0); ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--start-row", type=int, default=0); ap.add_argument("--end-row", type=int, default=0)
    ap.add_argument("--tag", default=""); ap.add_argument("--only-persona", action="store_true"); ap.add_argument("--only-edu", type=int, default=0)
    a = ap.parse_args()
    if a.skip_sha: SKIP = set(a.skip_sha.read_text().split())
    a.out.mkdir(parents=True, exist_ok=True)
    stem = a.parquet.stem + a.tag; SHARD = a.parquet.name; ONLY_PERSONA = a.only_persona
    dest = a.out / f"{stem}.jsonl"; cj = a.out / f"{stem}.counts.json"
    if cj.exists(): print("done already", stem); return
    tot = collections.Counter(); t0 = time.time()
    def gen():
        if a.parquet.suffix.lower() in (".jsonl", ".ndjson"):
            with a.parquet.open(encoding="utf-8") as source:
                for i, line in enumerate(source, 1):
                    if i <= a.start_row: continue
                    if a.end_row and i > a.end_row: return
                    try: row = json.loads(line)
                    except (json.JSONDecodeError, TypeError):
                        tot["invalid_jsonl"] += 1
                        continue
                    if not isinstance(row, dict):
                        tot["invalid_jsonl"] += 1
                        continue
                    if a.only_edu and (row.get("edu_int_score") or 0) != a.only_edu: tot["not_selected_edu"] += 1; continue
                    if a.min_edu and (row.get("edu_int_score") or 0) < a.min_edu: tot["below_edu_threshold"] += 1; continue
                    yield i, row
            return
        pf = pq.ParquetFile(a.parquet)
        i = 0
        for b in pf.iter_batches(batch_size=2000):
            rows = b.to_pylist()
            for r in rows:
                i += 1
                if i <= a.start_row: continue
                if a.end_row and i > a.end_row: return
                if a.only_edu and (r.get("edu_int_score") or 0) != a.only_edu: tot["not_selected_edu"] += 1; continue
                if a.min_edu and (r.get("edu_int_score") or 0) < a.min_edu: tot["below_edu_threshold"] += 1; continue
                yield i, r
    def chunks():
        buf = []
        for x in gen():
            buf.append(x)
            if len(buf) == 300: yield (a.name, buf); buf = []
        if buf: yield (a.name, buf)
    with mp.Pool(a.workers, initializer=_init, initargs=(SKIP, SHARD, ONLY_PERSONA)) as pool, dest.with_suffix(".tmp").open("w", encoding="utf8") as f:
        for out, c in pool.imap(work, chunks(), chunksize=1):
            tot.update(c)
            for l in out: f.write(l + "\n")
            if tot["examined"] % 30000 < 300: print(stem, dict(tot), round(time.time() - t0), flush=True)
    dest.with_suffix(".tmp").replace(dest)
    cj.write_text(json.dumps({"parquet": str(a.parquet), "min_edu": a.min_edu, "only_edu": a.only_edu, "screen_variant": SCREEN_VARIANT, "only_persona": a.only_persona, "start_row": a.start_row, "end_row": a.end_row, "counts": dict(tot), "seconds": time.time() - t0}, indent=1, sort_keys=True))
def _init(s, shard, op):
    global SKIP, SHARD, ONLY_PERSONA; SKIP = s; SHARD = shard; ONLY_PERSONA = op
if __name__ == "__main__": main()
