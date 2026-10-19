#!/usr/bin/env python3
"""IFEval-lite-120 generation + scoring for a Tensor64 checkpoint (scorecard dimension 2: instruction following).
Same framing/decoding machinery as the locked 48x128 eval (shared eval module, not edited): 'User: <prompt>\\nAssistant:', T=0.7, top-k 40, per-prompt
seed 1996+1000*i, <=128 new tokens, EOS stops.  Writes generations.jsonl + receipt.json (strict/loose prompt- and instruction-level accuracy,
per-instruction breakdown, and the response-efficiency stats of these generations)."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.t64_quality import eval_english_facts_checkpoint_v2 as ev  # noqa: E402
from experiments.t64_quality import ifeval_lite_v1 as L  # noqa: E402

FIXTURE = REPO / "experiments/t64_quality/ifeval_en_lite_120_v1.jsonl"


def _load_fixture(fixture: Path, limit: int | None):
    items = [json.loads(line) for line in fixture.open()]
    return items if limit is None else items[:limit]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--checkpoint-sha256", required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--seed", type=int, default=1996)
    ap.add_argument("--fixture", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--engram-mute", action="store_true",
                    help="bypass the checkpoint's Engram branch for this evaluation only")
    ap.add_argument("--head-fp16", action="store_true",
                    help="use an FP16 output-head copy while retaining fake-quant input embeddings")
    a = ap.parse_args()
    if ev.sha256(a.checkpoint) != a.checkpoint_sha256.lower():
        raise SystemExit("checkpoint SHA mismatch")
    tok = ev.locked_tokenizer(a.tokenizer)
    import torch
    dev = torch.device(a.device)
    model, meta = ev.strict_checkpoint_model(
        a.checkpoint, dev, engram_mute=a.engram_mute, head_fp16=a.head_fp16,
    )
    fixture = a.fixture or FIXTURE
    limit = a.limit
    if limit is None and a.fixture is None:
        limit = 120
    items = _load_fixture(fixture, limit)
    a.outdir.mkdir(parents=False, exist_ok=False)
    recs, resp = [], []
    t0 = time.monotonic()
    with (a.outdir / "generations.jsonl").open("x", encoding="utf-8") as f:
        for i, it in enumerate(items):
            text, ids, stopped = ev.seeded_generate(model, tok, it["prompt"], dev, a.seed + 1000 * i, a.max_new_tokens, 0.7, 40)
            sc = L.score(it, text)
            rec = {"id": it["id"], "prompt": it["prompt"], "instruction_id_list": it["instruction_id_list"], "continuation": text,
                   "tokens_generated": len(ids), "stop_reason": stopped, "generation_cap": a.max_new_tokens,
                   "strict": sc["strict"], "loose": sc["loose"]}
            recs.append(rec); resp.append(text)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    summ = L.summarize(items, resp)
    toks = [r["tokens_generated"] for r in recs]
    receipt = {"schema": "t64-ifeval-lite-v1", "n_prompts": len(items), "checkpoint_sha256": a.checkpoint_sha256.lower(),
               "checkpoint_path": str(a.checkpoint), "fixture_path": str(fixture.resolve()), "fixture_sha256": ev.sha256(fixture), "tokenizer_sha256": ev.EXPECTED_TOK_SHA,
               "max_new_tokens": a.max_new_tokens, "seed": a.seed, "temperature": 0.7, "top_k": 40, "result": summ,
               "efficiency": {"median_tokens": statistics.median(toks), "clean_eos_rate": round(sum(r["stop_reason"] == "eos" for r in recs) / len(recs), 4)},
               "model_meta": {k: meta.get(k) for k in (
                   "step", "num_parameters", "checkpoint_class", "engram_muted", "output_head_mode",
               )},
               "elapsed_seconds": round(time.monotonic() - t0, 1), "created_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    (a.outdir / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
