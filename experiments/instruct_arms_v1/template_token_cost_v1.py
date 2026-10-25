#!/usr/bin/env python3
"""Token cost of the existing 'User: ..\\nAssistant:' framing versus the 'U:..\\nA:' framing proposed by ChatGPT thread 14.

Inputs: the frozen 8K student tokenizer (sha256 prefix 1e2fcb26) and the two repo prompt sets
(hand-written paraphrase 200, IFEval-lite 120). CPU only, deterministic, no model, no network.
Label: ANALYTIC token counts on repo-own prompts (not a latency; ms/token comes from the simulator or console).
Writes template_token_cost_v1_RESULT.json next to this file when run as a script.
"""
import hashlib
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
QUALITY = HERE.parent / "t64_quality"
TOKENIZER_SHA8 = "1e2fcb26"
SETS = ("ifeval_en_paraphrase_v1.jsonl", "ifeval_en_lite_120_v1.jsonl")


def count(tok, rows):
    bare, old, new = [], [], []
    for r in rows:
        p = r["prompt"]
        bare.append(len(tok.encode(p).ids))
        old.append(len(tok.encode("User: " + p + "\nAssistant:").ids))
        new.append(len(tok.encode("U:" + p + "\n" + "A:").ids))
    d = [n - o for n, o in zip(new, old)]
    return {
        "n": len(rows),
        "bare_mean": round(statistics.mean(bare), 2),
        "existing_mean": round(statistics.mean(old), 2),
        "proposed_mean": round(statistics.mean(new), 2),
        "existing_overhead": round(statistics.mean(o - b for o, b in zip(old, bare)), 2),
        "proposed_overhead": round(statistics.mean(n - b for n, b in zip(new, bare)), 2),
        "proposed_minus_existing_mean": round(statistics.mean(d), 3),
        "proposed_fewer": sum(x < 0 for x in d),
        "same": sum(x == 0 for x in d),
        "proposed_more": sum(x > 0 for x in d),
    }


def run():
    from tokenizers import Tokenizer
    path = QUALITY / "tokenizer.json"
    sha8 = hashlib.sha256(path.read_bytes()).hexdigest()[:8]
    if sha8 != TOKENIZER_SHA8:
        raise RuntimeError("tokenizer is not the frozen 8K student tokenizer: " + sha8)
    tok = Tokenizer.from_file(str(path))
    out = {"tokenizer_sha8": sha8, "vocab": tok.get_vocab_size()}
    for name in SETS:
        rows = [json.loads(line) for line in (QUALITY / name).read_text().splitlines() if line.strip()]
        out[name] = count(tok, rows)
    return out


if __name__ == "__main__":
    res = run()
    (HERE / "template_token_cost_v1_RESULT.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
