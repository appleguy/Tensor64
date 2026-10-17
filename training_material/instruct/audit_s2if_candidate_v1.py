#!/usr/bin/env python3
"""Independent re-audit of the compiled S2-IF corpus: re-reads the final dialogue JSONL (not the build intermediates) and re-checks
IFEval-541 8-gram disjointness (all turns), IFEval-lite-120 / locked-48 / factual-700 contamination (screen_existing_sft_v1 reference code),
external SmolTalk test first-prompt hashes, constraint satisfaction of every constraint row, role-framed Tulu openers, train/val prompt
disjointness, token/length stats and clean-EOS rate from the compiled .bin files.  Writes one JSON audit file."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import statistics
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))
import build_s2if_candidate_v1 as B  # noqa: E402
import s2if_constraints_v1 as C  # noqa: E402
import screen_existing_sft_v1 as SC  # noqa: E402
from experiments.t64_quality.build_document_disjoint_corpus_v2 import hash_to_val  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--compiled", type=Path, required=True)
    ap.add_argument("--ifeval", type=Path, required=True)
    ap.add_argument("--ifeval-lite", type=Path, default=REPO / "experiments/t64_quality/ifeval_en_lite_120_v1.jsonl")
    ap.add_argument("--ext-hashes", type=Path, required=True)
    ap.add_argument("--tokenizer-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ifeval-dir", type=Path, default=Path("/Volumes/NVM/Tensor64-Private/working/t64q1/ifeval_official_20261015"))
    a = ap.parse_args()
    dec = B.Decon(a.ifeval, a.ifeval_dir, "v2")
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(a.tokenizer_dir / "tokenizer.json"))
    eos = tk.token_to_id("<|endoftext|>")
    ife, n = B.load_ifeval(a.ifeval)
    lite_keys = {json.loads(l)["key"] for l in a.ifeval_lite.open()}
    ife_all = {json.loads(l)["key"] for l in a.ifeval.open()}
    ref = SC.load_eval_reference(REPO)
    ext = {x.strip() for x in a.ext_hashes.read_text().split() if x.strip()}
    rows = [json.loads(l) for l in a.rows.open(encoding="utf-8")]
    res = collections.Counter()
    lens = collections.defaultdict(list)
    for r in rows:
        m = r["messages"]
        src = "constraint_" + r["id"].split(":")[0] if r["id"].startswith(("smolcon", "tulu_if")) else "s1v3_c96"
        res["rows:" + src] += 1
        for t in m:
            if any(g in ife for g in B.grams(t["content"].lower().split())):
                res["ifeval541_strict_8gram_row_turn_hits(v1 rule)"] += 1
        if dec.v2_hit(m[0]["content"], [t["content"] for t in m]):
            res["ifeval541_v2_rule_hits(topic_8gram_or_jaccard)"] += 1
        if SC.contamination(m, ref, ext):
            res["locked48_fl700_or_external_hash_hits"] += 1
        if not all(ch.isascii() for t in m for ch in t["content"]):
            res["non_ascii_rows"] += 1
        if r["id"].startswith("tulu_if:") and B.ROLE.match(m[0]["content"]):
            res["tulu_role_opener_rows"] += 1
        if r["id"].startswith("smolcon:"):
            cs, why = C.parse(m[0]["content"])
            if why or C.verify(cs, m[1]["content"]):
                res["constraint_recheck_failures"] += 1
        lens[src].append(len(tk.encode(m[-1]["content"]).ids))
    groups = collections.defaultdict(set)
    for split in ("train", "val"):
        pass
    # prompt-disjoint split check using the builder's own hash rule
    salt = "t64-v2-1996"
    manifest = json.loads((a.compiled / "build_manifest.json").read_text())
    ppm = manifest["val_ppm"]
    val_g, train_g = set(), set()
    for r in rows:
        (val_g if hash_to_val(r["source_group"], ppm, salt) else train_g).add(r["source_group"])
    res["val_prompt_groups"] = len(val_g)
    res["train_prompt_groups"] = len(train_g)
    res["train_val_group_overlap"] = len(val_g & train_g)
    # compiled bins: clean EOS per doc, token totals
    eos_ok = collections.Counter()
    for split in ("train", "val"):
        toks = np.fromfile(a.compiled / f"{split}_dialogue.bin", dtype=np.uint16)
        mask = np.fromfile(a.compiled / f"{split}_dialogue.assistant_mask.bin", dtype=np.uint8)
        spans = [json.loads(l) for l in (a.compiled / f"{split}_dialogue.doc_spans.jsonl").open()]
        for sp in spans:
            eos_ok[split + ":docs"] += 1
            eos_ok[split + ":ends_with_eos"] += int(toks[sp["end"] - 1] == eos)
            eos_ok[split + ":eos_is_loss_target"] += int(mask[sp["end"] - 1] == 1)
        eos_ok[split + ":tokens"] = int(len(toks))
        eos_ok[split + ":assistant_target_tokens"] = int(mask.sum())
    res.update({k: v for k, v in eos_ok.items()})
    stats = {}
    for src, v in lens.items():
        v = sorted(v)
        stats[src] = {"n": len(v), "median": statistics.median(v), "mean": round(sum(v) / len(v), 1), "p90": v[int(0.9 * len(v)) - 1], "max": v[-1], "over_96": sum(x > 96 for x in v)}
    out = {"counters": dict(res), "assistant_token_stats_no_eos": stats, "ifeval_prompts": n, "ifeval_lite_in_541": sorted(lite_keys) and lite_keys <= ife_all,
           "locked48_factual700_questions": ref["n_questions"], "external_hash_count": len(ext)}
    a.out.write_text(json.dumps(out, indent=1, sort_keys=True))
    print(json.dumps(out, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
