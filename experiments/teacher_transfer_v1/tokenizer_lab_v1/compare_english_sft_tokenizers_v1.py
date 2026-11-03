#!/usr/bin/env python3
"""Compare independently pinned UNTRAINED Mellum 16K students on English SFT sample.

No actual teacher model, CE/KD training, GPU, physical N64 or inference service.
Original TRAIN candidate sampled data is private and unapproved for new weights;
only aggregate diagnostics with SHA pins may be shared.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import statistics
import time

FIXTURES = {
    "plain_english": "Hello! I like the Nintendo 64.",
    "markdown": "# Heading\n- English list\n**bold** and [link](https://example.net)",
    "thinking_delimiters_as_bytes": "<think>checking</think> The answer is yes.",
    "role_delimiters_as_bytes": "<|im_start|>assistant<|im_end|><|eot_id|>",
    "code_and_json": "Use \x60print(1)\x60 or {\"status\":\"ok\"}.",
    "unicode_fallback": "café, 12 μs, Δ x ≥ 3, 中文, 日本語, 🎮",
}

def sha_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

def percentile(values, p):
    values = sorted(values)
    if not values:
        raise ValueError("Empty input")
    return values[min(len(values)-1, int((len(values)-1)*p))]

def relative_token_change_ci(baseline, candidate, iterations=400, seed=20261102):
    if len(baseline) != len(candidate) or not baseline:
        raise ValueError("Paired documents missing")
    n = len(baseline)
    samples = []
    rng = random.Random(seed)
    for _ in range(iterations):
        picks = [rng.randrange(n) for _ in range(n)]
        base_total = sum(baseline[i] for i in picks)
        cand_total = sum(candidate[i] for i in picks)
        samples.append(100*(cand_total/base_total-1))
    return [round(percentile(samples,.025),6),
            round(percentile(samples,.975),6)]

def compare(input_path, manifest_path, output):
    if output.exists():
        raise FileExistsError("Comparison receipt is write-once")
    config = json.loads(manifest_path.read_text(encoding="utf-8"))
    if config.get("schema") != "t64-english-sft-candidate-tokenizer-compare-v1":
        raise ValueError("Comparison manifest schema mismatch")
    if Path(config["input_path"]).resolve() != input_path.resolve():
        raise ValueError("Source manifest/argument mismatch")
    input_sha = sha_file(input_path)
    if input_sha != config["input_sha256"]:
        raise ValueError("Private sample SHA drift")
    rows = [json.loads(line) for line in
            input_path.read_text(encoding="utf-8").splitlines() if line]
    if not rows:
        raise ValueError("Empty sample")
    texts = []
    per_document_raw = []
    for row in rows:
        if not isinstance(row.get("messages"), list):
            raise ValueError("Malformed SFT candidate")
        answers = [m["content"] for m in row["messages"] if m["role"]=="assistant"]
        if not answers:
            raise ValueError("Missing assistant output")
        for answer in answers:
            if not answer.isascii():
                raise ValueError("Not a plain ASCII core candidate")
        texts.append(answers)
        per_document_raw.append(sum(len(a.encode("utf-8")) for a in answers))
    raw_bytes = sum(per_document_raw)
    from tokenizers import Tokenizer
    cases = {}
    baseline = None
    expected_cases = ["selected_v2","native_merge","native_merge_cap16",
                      "native_merge_cap16_fast"]
    if set(config["tokenizers"]) != set(expected_cases):
        raise ValueError("Expected exactly four pinned Mellum student arms")
    for name in expected_cases:
        arm = config["tokenizers"][name]
        path = Path(arm["path"])
        if sha_file(path) != arm["sha256"]:
            raise ValueError("Private student tokenizer source SHA drift")
        model = Tokenizer.from_file(str(path))
        if model.get_vocab_size(with_added_tokens=True) != 16384:
            raise ValueError("Original student geometry changed")
        fixture_stats = {}
        for fixture, example in FIXTURES.items():
            ids = model.encode(example, add_special_tokens=False).ids
            decoded = model.decode(ids, skip_special_tokens=False)
            if decoded != example or any(not 2 <= v < 16384 for v in ids):
                raise ValueError(f"Source token syntax/Unicode ID roundtrip failed: {name}/{fixture}")
            fixture_stats[fixture] = {"tokens": len(ids),
                "exact_bytes": True,
                "special_control_ids_not_inferred_from_text": True}
        tokens_by_doc = []
        t0 = time.perf_counter()
        for answers in texts:
            count = 0
            for answer in answers:
                ids = model.encode(answer, add_special_tokens=False).ids
                if model.decode(ids, skip_special_tokens=False) != answer:
                    raise ValueError(f"Student encoding drift on SFT: {name}")
                count += len(ids)
            tokens_by_doc.append(count)
        elapsed = time.perf_counter() - t0
        count = sum(tokens_by_doc)
        case = {"tokenizer_sha256": arm["sha256"], "student_vocab_ids": 16384,
                "documents": len(rows), "source_answer_bytes": raw_bytes,
                "student_tokens": count,
                "raw_bytes_per_generated_student_token": round(raw_bytes/count,7),
                "student_tokens_per_1000_raw_bytes": round(count*1000/raw_bytes,7),
                "median_tokens_per_dialogue": percentile(tokens_by_doc,.5),
                "p95_tokens_per_dialogue": percentile(tokens_by_doc,.95),
                "host_cpu_encode_and_verify_ms": round(1000*elapsed,3),
                "host_cpu_raw_mib_per_sec": round((raw_bytes/1048576)/elapsed,4),
                "representability_fixture_results": fixture_stats}
        if baseline is None:
            baseline = tokens_by_doc
            case["token_change_vs_selected_percent"] = 0.0
            case["paired_bootstrap_ci95_pp"] = [0.0,0.0]
        else:
            case["token_change_vs_selected_percent"] = round(
                100*(count/sum(baseline)-1),7)
            case["paired_bootstrap_ci95_pp"] = relative_token_change_ci(
                baseline, tokens_by_doc)
        cases[name] = case
    report = {"schema":"t64-english-first-sft-tokenizer-compare-v1",
        "role":"EXPLORE on already filtered private SFT candidate sample; NOT an independent quality lockbox",
        "source_sample_sha256":input_sha,
        "input_manifest_sha256":sha_file(manifest_path),
        "documents":len(rows), "answer_raw_bytes":raw_bytes,
        "candidate_student_models_untrained":True,
        "student_tokenizer_model_original_sha_verified":True,
        "all_fixture_roundtrips_exact":True,
        "control_marker_bytes_are_not_special_ID_semantics":True,
        "template_and_native_EOS_EOT_not_qualified":True,
        "model_weights_or_logits_used":False,
        "trained_student_quality_proven":False,
        "physical_N64_measured":False,
        "gpu_used":False,
        "cases":cases,
        "retention":"Private original sample kept until >=2026-11-30; commit aggregate/reader source only."
    }
    with output.open("x", encoding="utf-8") as f:
        json.dump(report, f, sort_keys=True, indent=2)
        f.write("\n")
    return report

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    out = compare(args.input,args.manifest,args.output)
    print("ENGLISH_SFT_TOKENIZER_COMPARISON_OK",json.dumps({
        "cases":{name:{"toks":v["student_tokens"],
                       "bytes_per_token":v["raw_bytes_per_generated_student_token"],
                       "change_pct":v["token_change_vs_selected_percent"],
                       "ci95":v["paired_bootstrap_ci95_pp"]}
            for name,v in out["cases"].items()},
        "documents":out["documents"],
        "raw_bytes":out["answer_raw_bytes"],
        "sha256":sha_file(args.output)},sort_keys=True))

if __name__=="__main__":
    main()
