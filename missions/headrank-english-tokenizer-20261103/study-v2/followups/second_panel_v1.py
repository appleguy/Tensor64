#!/usr/bin/env python3
"""CPU-only, write-once HOST re-measurement of the eight SCO-513 tokenizer candidates
on the second identical-bytes panel (96-row authored UTF-8 curriculum, eval-only).

SCO-637. No GPU, no training, no lease, no SC64. Every number here is HOST evidence:
each candidate encodes exactly the same original bytes (prompt and reference parts
measured separately, never the rendered frame), rows failing the candidate ABI are
rejected identically for every candidate (fail-closed, no normalization, no
transliteration, no replacement), and decode must reproduce the exact input text.

Panel: TENSOR64_UTF8_CURRICULUM_V1.jsonl (assistant-authored, NOT a lockbox, NOT
rights-cleared training data; 96 rows, small). The first-panel DECISION.md section 5
claim under test: native 16K > Lightning > Mellum on assistant bytes/token.
"""
import argparse, collections, hashlib, json, math, os, platform, re, sys, time
from pathlib import Path
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("RAYON_NUM_THREADS", "2")
import tokenizers
from tokenizers import Tokenizer

PANEL_SHA = "a50eb914130170bc910bc90f6db9eae6def50449d37c1086bfd7557b08b595d3"
ABI_SHA = "3ac45821afe671c4e5be15ce0ae337e8335724cc543ab6b4c7f786308dfd8750"
PANEL = "/Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/teacher_transfer_v1/tokenizer_lab_v1/TENSOR64_UTF8_CURRICULUM_V1.jsonl"
ABI = "/Volumes/NVM/AI_Coding_Projects/Tensor64/missions/headrank-english-tokenizer-20261103/study-v2/tokenizer/candidate_abi_v1.json"
RUN01 = "/Volumes/NVM/Tensor64-Private/working/training_panel/headrank_english_tokenizer_20261103_study_v2/run01"
MELLUM = "/Volumes/NVM/Tensor64-Private/working/training_panel/distillation_tokenizer_20261022/teacher_expansion_20261102/selected_optimized_ascii16k_v1_run01/Mellum2_OPTIMIZED_ASCII16K_STUDENT_UNTRAINED.tokenizer.json"
NATIVE_SHAS = {
    "english_ascii_8192_uncapped": "60745bf5d47253f3e977f7cff69ab96e4e21967f049dd1d2e904f76f9820e013",
    "english_ascii_12288_uncapped": "76b5734f70f971e3cca847578f7c6850942bdca7b630bb30bc20633e15a889aa",
    "english_ascii_16384_uncapped": "dd5f27c2d4c0cc8bd44082f29f1658b554c0e505a8e32c444cfb5aef52ed0552",
    "english_ascii_16384_cap48": "b0f043b77618893a7e6975416a5ba00ea8f07aeffd9c164cbb97e506aa461a07",
    "english_ascii_24576_uncapped": "3cbb782985d2f6e7401c5daebc57f12aa0bd2c9ecdbb8a2d28f89b5d4aa4fc5e",
    "english_ascii_32768_uncapped": "935c488bb214891fd201adcfadc41391bd7aee55e56f78764b29c1155e364057",
}
LIGHTNING_SHA = "b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98"
MELLUM_SHA = "cd8250ba09636b61cfd6a235a1eba55093bf717bc7c400a9dfe4c4c68d875582"
REPLAY_SHA = "dd5f27c2d4c0cc8bd44082f29f1658b554c0e505a8e32c444cfb5aef52ed0552"
# DECISION.md section 5, first HOST panel (assistant bytes/token).
SECTION5_FIRST_PANEL = {"english_ascii_16384_uncapped": 4.674161, "teacher_subset_16384": 4.183094, "Mellum2_OPTIMIZED_ASCII16K": 4.108473}
SECTION5_ORDER = ("english_ascii_16384_uncapped", "teacher_subset_16384", "Mellum2_OPTIMIZED_ASCII16K")
PARTS = ("prompt", "illustrative_reference")
WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")

def sha(data): return hashlib.sha256(data).hexdigest()
def read_pin(path, expected):
    data = Path(path).read_bytes()
    if sha(data) != expected: raise ValueError("SHA-256 mismatch for " + str(path))
    return data
def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
def q(values, p):
    """study.py linear-interpolation quantile (same convention as the first panel)."""
    if not values: return None
    v = sorted(values); pos = (len(v)-1)*p
    a,b = math.floor(pos), math.ceil(pos)
    return v[a] + (v[b]-v[a])*(pos-a)

def load_abi(path):
    """Allowed byte set and reserved control spellings, taken from the ABI file itself."""
    abi = json.loads(read_pin(path, ABI_SHA))
    allowed = set(abi["allowed_bytes"])
    controls = tuple("<|t64_" + name + "|>" for name in sorted(abi["native_control_ids"]))
    return abi, allowed, controls

def validate_text(text, allowed, controls):
    """Fail-closed ABI check for one part. Returns a list of problems (empty = clean).
    No normalization, transliteration, replacement or deletion anywhere."""
    problems = []
    for ch in text:
        o = ord(ch)
        if o not in allowed: problems.append({"char": ch, "codepoint": o, "reason": "byte_not_in_abi_allowed_set"})
    for spell in controls:
        if spell in text: problems.append({"char": spell, "codepoint": None, "reason": "reserved_native_control_spelling"})
    return problems

def admit_rows(rows, allowed, controls):
    """Candidate-independent admission. A row is included only if BOTH parts are clean;
    rejection lists every offending part/character. Returns (included, rejected)."""
    included, rejected = [], []
    for r in rows:
        problems = {part: validate_text(r[part], allowed, controls) for part in PARTS}
        if any(problems.values()):
            rejected.append({"id": r["id"], "family": r["family"],
                             "problems": {part: ps for part, ps in problems.items() if ps}})
        else:
            included.append(r)
    return included, rejected

def admission_summary(included):
    by_family = collections.Counter(r["family"] for r in included)
    totals = {}
    for part in PARTS:
        text = "\n".join(r[part] for r in included)  # joined only for word counting; bytes summed per row
        totals[part] = {
            "rows": len(included),
            "bytes": sum(len(r[part].encode("utf-8")) for r in included),
            "words": len(WORD.findall(text))}
    return {"included_rows": len(included), "by_family": dict(sorted(by_family.items())), "totals": totals}

def measure_candidate(name, tok, included, native):
    """Encode each included row's prompt and reference separately; roundtrip every one;
    aggregate per family and per part; isolated per-word encode lengths for fertility."""
    fam = collections.defaultdict(lambda: {p: {"bytes": 0, "tokens": 0} for p in PARTS})
    part_tot = {p: {"bytes": 0, "tokens": 0} for p in PARTS}
    word_len = {p: [] for p in PARTS + ("pooled",)}
    rt_fail = 0
    for r in included:
        for part in PARTS:
            text = r[part]
            ids = tok.encode(text, add_special_tokens=False).ids
            if tok.decode(ids, skip_special_tokens=False) != text: rt_fail += 1
            nb, nt = len(text.encode("utf-8")), len(ids)
            part_tot[part]["bytes"] += nb; part_tot[part]["tokens"] += nt
            fam[r["family"]][part]["bytes"] += nb; fam[r["family"]][part]["tokens"] += nt
            for w in WORD.findall(text):
                wl = len(tok.encode(w, add_special_tokens=False).ids)
                word_len[part].append(wl); word_len["pooled"].append(wl)
    def bpt(t): return t["bytes"]/t["tokens"] if t["tokens"] else None
    pooled = {"bytes": sum(t["bytes"] for t in part_tot.values()),
              "tokens": sum(t["tokens"] for t in part_tot.values())}
    word_stats = {}
    for key in PARTS + ("pooled",):
        if key == "pooled":
            toks = pooled["tokens"]
            words = sum(len(WORD.findall(r[p])) for r in included for p in PARTS)
        else:
            toks = part_tot[key]["tokens"]
            words = sum(len(WORD.findall(r[key])) for r in included)
        word_stats[key] = {"words": words,
                           "pooled_tokens_per_word": toks/words if words else None,
                           "p95_isolated_pieces_per_word": q(word_len[key], 0.95)}
    return {"name": name, "evidence": "HOST", "native_candidate": native,
            "vocab_size": tok.get_vocab_size(), "included_rows": len(included),
            "prompt": dict(part_tot["prompt"], bytes_per_token=bpt(part_tot["prompt"])),
            "reference": dict(part_tot["illustrative_reference"], bytes_per_token=bpt(part_tot["illustrative_reference"])),
            "pooled": dict(pooled, bytes_per_token=bpt(pooled)),
            "by_family": {f: {p: dict(c, bytes_per_token=c["bytes"]/c["tokens"] if c["tokens"] else None)
                              for p, c in parts.items()} for f, parts in sorted(fam.items())},
            "word_stats": word_stats, "exact_roundtrip_failures": rt_fail}

def check_identity(results, adm):
    """Acceptance 1+2 guard: every candidate must report exactly the same included byte
    totals (same bytes encoded) and the same row count; roundtrips must be clean."""
    problems = []
    for d in results:
        for part in PARTS:
            want = adm["totals"][part]
            got = d[part if part == "prompt" else "reference"]
            if got["bytes"] != want["bytes"] or d["included_rows"] != adm["included_rows"]:
                problems.append("%s %s bytes/rows differ from admission" % (d["name"], part))
        if d["exact_roundtrip_failures"] != 0:
            problems.append("%s roundtrip failures: %d" % (d["name"], d["exact_roundtrip_failures"]))
    return problems

def section5_ranking(results):
    """Does the DECISION.md section 5 ordering (native16K > Lightning > Mellum) hold on
    this panel? The reference part is the assistant-side analogue; prompt and pooled are
    reported too. Deltas are relative % of bytes/token."""
    by = {d["name"]: d for d in results}
    out = {"first_panel_assistant_bytes_per_token": SECTION5_FIRST_PANEL,
           "first_panel_claimed_order": list(SECTION5_ORDER)}
    for metric, key in (("reference", "reference"), ("prompt", "prompt"), ("pooled", "pooled")):
        vals = {n: by[n][key]["bytes_per_token"] for n in SECTION5_ORDER}
        order = sorted(vals, key=vals.get, reverse=True)
        top = vals[SECTION5_ORDER[0]]
        deltas = {n: (vals[n]/top - 1.0) if top else None for n in SECTION5_ORDER}
        out[metric] = {"bytes_per_token": vals, "observed_order": order,
                       "delta_vs_native16K_pct": {n: (d*100.0 if d is not None else None) for n, d in deltas.items()},
                       "section5_order_holds": order == list(SECTION5_ORDER)}
    return out

def run(args):
    out = Path(args.out)
    if out.exists(): raise ValueError("write-once output already exists: " + str(out))
    out.mkdir(parents=True)
    abi, allowed, controls = load_abi(args.abi)
    panel_bytes = read_pin(args.panel, PANEL_SHA)
    rows = [json.loads(line) for line in panel_bytes.decode("utf-8").splitlines() if line.strip()]
    for r in rows:
        if sha(r["rendered_text"].encode("utf-8")) != r["text_sha256"]:
            raise ValueError("row text_sha256 mismatch: " + r["id"])
    included, rejected = admit_rows(rows, allowed, controls)
    adm = admission_summary(included)

    candidates = [(n, str(Path(args.run01)/(n + ".tokenizer.json")), s, True) for n, s in sorted(NATIVE_SHAS.items())]
    candidates.append(("teacher_subset_16384", str(Path(args.run01)/"teacher_subset_16384.tokenizer.json"), LIGHTNING_SHA, False))
    candidates.append(("Mellum2_OPTIMIZED_ASCII16K", args.mellum, MELLUM_SHA, False))
    replay = read_pin(Path(args.run01)/"english_ascii_16384_uncapped.replay.tokenizer.json", REPLAY_SHA)
    dup = {"path": str(Path(args.run01)/"english_ascii_16384_uncapped.replay.tokenizer.json"),
           "sha256": sha(replay), "byte_identical_to_english_ascii_16384_uncapped": sha(replay) == NATIVE_SHAS["english_ascii_16384_uncapped"]}

    results = []
    for name, path, expected, native in candidates:
        print("START " + name, flush=True)
        data = read_pin(path, expected)
        tok = Tokenizer.from_str(data.decode("utf-8"))
        d = measure_candidate(name, tok, included, native)
        d["tokenizer_path"] = path; d["tokenizer_sha256"] = expected
        dump(out/(name + ".result.json"), d)
        results.append(d)
        print(json.dumps({"done": name, "ref_bpt": d["reference"]["bytes_per_token"],
                          "prompt_bpt": d["prompt"]["bytes_per_token"],
                          "tokens": d["pooled"]["tokens"], "roundtrip_failures": d["exact_roundtrip_failures"]}), flush=True)
    identity = check_identity(results, adm)
    if identity: raise ValueError("identity violations: " + json.dumps(identity))
    ranking = section5_ranking(results)
    dump(out/"input_manifest.json", {
        "evidence": "HOST", "scope": "SCO-637 second identical-bytes panel re-measurement",
        "panel_path": args.panel, "panel_sha256": PANEL_SHA, "panel_bytes": len(panel_bytes),
        "panel_rows": len(rows),
        "panel_labels": ["AUTHORED (assistant-authored, not fact-reviewed)", "eval-only diagnostic (not training, not lockbox)",
                         "small: 96 rows; %d included after ABI admission" % adm["included_rows"]],
        "panel_row_text_sha256_rechecked": True,
        "abi_path": args.abi, "abi_sha256": ABI_SHA, "abi_schema": abi["schema"],
        "abi_unsupported_input_policy": abi["unsupported_input"],
        "candidates": [{ "name": n, "path": p, "sha256": s, "native": f} for n, p, s, f in candidates],
        "replay_duplicate_check": dup,
        "prompt_reference_measured_separately": True, "rendered_text_used": False,
        "normalization": "none; original bytes preserved; fail-closed rejection",
        "python": sys.version, "platform": platform.platform(), "tokenizers": tokenizers.__version__,
        "script_sha256": sha(Path(__file__).read_bytes()),
        "gpu_used": False, "training_performed": False, "lease": None, "sc64": False})
    dump(out/"panel_admission.json", {
        "evidence": "HOST", "rows_total": len(rows),
        "included_rows": adm["included_rows"], "rejected_rows": len(rejected),
        "included_by_family": adm["by_family"], "included_totals": adm["totals"],
        "rejection_policy": "row rejected for any part with a non-ABI byte or reserved <|t64_NAME|> spelling; identical for all candidates; no normalization",
        "rejected": sorted(rejected, key=lambda r: r["id"])})
    dump(out/"section5_ranking.json", {
        "evidence": "HOST", "claim": "DECISION.md section 5: native16K 4.674161 > Lightning 4.183094 > Mellum 4.108473 assistant bytes/token (first panel)",
        "panel": "second identical-bytes panel, %d included rows, AUTHORED/eval-only/small" % adm["included_rows"],
        "reference_is_assistant_analogue": True, **ranking})
    dump(out/"results.json", {"evidence": "HOST", "identity_violations": [],
                              "included_rows": adm["included_rows"], "rejected_rows": len(rejected),
                              "candidates": results})
    manifest = {p.relative_to(out).as_posix(): {"bytes": p.stat().st_size, "sha256": sha(p.read_bytes())}
                for p in sorted(out.rglob("*")) if p.is_file()}
    dump(out/"SHA256_MANIFEST.json", manifest)
    print("COMPLETE " + str(out), flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", default=PANEL)
    parser.add_argument("--abi", default=ABI)
    parser.add_argument("--run01", default=RUN01)
    parser.add_argument("--mellum", default=MELLUM)
    parser.add_argument("--out", required=True)
    run(parser.parse_args())
