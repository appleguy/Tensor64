#!/usr/bin/env python3
"""Independent re-audit of the compiled S4 large-scale SFT corpus (Relaxed Filters):
Re-reads the final dialogue JSONL (not the build intermediates) and re-checks:
- IFEval-541 8-gram disjointness (all turns, strict & v2 topic 8-gram + Jaccard)
- Locked-48 and Factual-700 contamination (screen_existing_sft_v1 reference code)
- External SmolTalk test first-prompt hashes
- Non-Latin script characters (Rule 4: Latin accented allowed, non-Latin dropped)
- Latin accented characters count (confirming relaxed Rule 4 is active)
- Train/val prompt disjointness
- Token/length stats and clean-EOS rate from the compiled .bin and assistant_mask.bin files
- Assistant turns over 96 tokens: must be exactly 0
Writes one JSON audit file.
"""
from __future__ import annotations

import array
import argparse
import collections
import json
import statistics
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

import build_s2if_candidate_v1 as S2  # noqa: E402
import s2if_constraints_v1 as C  # noqa: E402
import screen_existing_sft_v1 as SC  # noqa: E402
from experiments.t64_quality.build_document_disjoint_corpus_v2 import hash_to_val  # noqa: E402


def is_latin_script(text: str) -> bool:
    for ch in text:
        if ch.isalpha():
            name = unicodedata.name(ch, "")
            if not name.startswith("LATIN "):
                return False
    return True


def has_latin_accented(text: str) -> bool:
    for ch in text:
        if ch.isalpha() and not ch.isascii():
            name = unicodedata.name(ch, "")
            if name.startswith("LATIN "):
                return True
    return False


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

    dec = S2.Decon(a.ifeval, a.ifeval_dir, "v2")
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(a.tokenizer_dir / "tokenizer.json"))
    eos = tk.token_to_id("<|endoftext|>")

    ife, n = S2.load_ifeval(a.ifeval)
    lite_keys = {json.loads(l)["key"] for l in a.ifeval_lite.open()}
    ife_all = {json.loads(l)["key"] for l in a.ifeval.open()}
    ref = SC.load_eval_reference(REPO)
    ext = {x.strip() for x in a.ext_hashes.read_text().split() if x.strip()}

    rows = [json.loads(l) for l in a.rows.open(encoding="utf-8")]
    res = collections.Counter()
    lens = collections.defaultdict(list)

    for r in rows:
        m = r["messages"]
        rid = r.get("id", "")
        if rid.startswith("smolcon:"):
            src = "constraint_smolcon"
        elif rid.startswith("tulu_if:"):
            src = "constraint_tulu_if"
        elif rid.startswith(("self_id:", "self_identity:")):
            src = "self_identity"
        elif rid.startswith("smoltalk_s4:"):
            sub = (r.get("provenance") or {}).get("subsource") or "smoltalk_s4"
            src = f"smol_{sub}"
        else:
            src = "s1v3_c96"
        res["rows:" + src] += 1

        for t in m:
            if any(g in ife for g in S2.grams(t["content"].lower().split())):
                res["ifeval541_strict_8gram_row_turn_hits(v1 rule)"] += 1
        if dec.v2_hit(m[0]["content"], [t["content"] for t in m]):
            res["ifeval541_v2_rule_hits(topic_8gram_or_jaccard)"] += 1
        if SC.contamination(m, ref, ext):
            res["locked48_fl700_or_external_hash_hits"] += 1
        if not all(is_latin_script(t["content"]) for t in m):
            res["non_latin_script_rows"] += 1
        if any(has_latin_accented(t["content"]) for t in m):
            res["latin_accented_accepted_rows"] += 1
        if rid.startswith("smolcon:"):
            cs, why = C.parse(m[0]["content"])
            if why or C.verify(cs, m[1]["content"]):
                res["constraint_recheck_failures"] += 1

        # Check lengths of all assistant turns
        for turn in m:
            if turn["role"] == "assistant":
                tok_len = len(tk.encode(turn["content"]).ids)
                lens[src].append(tok_len)
                if tok_len > 96:
                    res["assistant_turns_over_96"] += 1

    # Prompt-disjoint split check using the builder's own hash rule
    salt = "t64-v2-1996"
    manifest = json.loads((a.compiled / "build_manifest.json").read_text())
    ppm = manifest["val_ppm"]
    val_g, train_g = set(), set()
    for r in rows:
        (val_g if hash_to_val(r["source_group"], ppm, salt) else train_g).add(r["source_group"])
    res["val_prompt_groups"] = len(val_g)
    res["train_prompt_groups"] = len(train_g)
    res["train_val_group_overlap"] = len(val_g & train_g)

    # Compiled bins: clean EOS per doc, token totals
    eos_ok = collections.Counter()
    for split in ("train", "val"):
        toks = array.array("H")
        with (a.compiled / f"{split}_dialogue.bin").open("rb") as f:
            toks.frombytes(f.read())
        mask = array.array("B")
        with (a.compiled / f"{split}_dialogue.assistant_mask.bin").open("rb") as f:
            mask.frombytes(f.read())
        spans = [json.loads(l) for l in (a.compiled / f"{split}_dialogue.doc_spans.jsonl").open()]
        for sp in spans:
            eos_ok[split + ":docs"] += 1
            eos_ok[split + ":ends_with_eos"] += int(toks[sp["end"] - 1] == eos)
            eos_ok[split + ":eos_is_loss_target"] += int(mask[sp["end"] - 1] == 1)
        eos_ok[split + ":tokens"] = int(len(toks))
        eos_ok[split + ":assistant_target_tokens"] = int(mask.count(1))
    res.update({k: v for k, v in eos_ok.items()})

    stats = {}
    for src, v in lens.items():
        v = sorted(v)
        stats[src] = {
            "n": len(v),
            "median": statistics.median(v),
            "mean": round(sum(v) / len(v), 1),
            "p90": v[int(0.9 * len(v)) - 1] if v else 0,
            "max": v[-1] if v else 0,
            "over_96": sum(x > 96 for x in v)
        }

    out_obj = {
        "counters": dict(sorted(res.items())),
        "assistant_token_stats_no_eos": stats,
        "ifeval_prompts": n,
        "ifeval_lite_in_541": lite_keys <= ife_all,
        "locked48_factual700_questions": len(ref),
        "external_hash_count": len(ext)
    }

    a.out.write_text(json.dumps(out_obj, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out_obj, indent=1))


if __name__ == "__main__":
    main()
