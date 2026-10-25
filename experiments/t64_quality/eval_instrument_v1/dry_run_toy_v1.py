#!/usr/bin/env python3
"""CPU dry run of the whole calibration pipeline on a TOY checkpoint ladder (not a Tensor64 result).

A tiny real T64CSHybrid (CPU, a few seconds per model) is trained on a toy text with two kinds of question:
  - `arc_easy` (toy): "what color is the <object>?" with a fixed object -> color fact, so the answer is learnable;
  - `csqa` (toy): "what is the code of the <object>?" with a code drawn at random from 8 words, so only the word
    frequencies are learnable and the gold choice is chance for any model (the floor case).
One run (seed 0) is snapshotted at several step counts (the ladder: more training tokens, same recipe); four more runs
(seeds 1-4) are trained to the last step with the identical recipe (the seed spread). Every snapshot is scored with the
real scoring path (`nll_dump.score_choices`, items in the public-set format, written with `write_items`), the dumps are
listed in a spec, and `calibrate.calibrate` judges the three tests. Observed with the defaults (36 s on 2 CPU threads,
256 calibration-view items per set; the toy is NOT tuned to produce this): bits per byte enters the decision set for
both sets; csqa accuracy is FLOOR (chance by construction, it keeps bits per byte only); arc_easy accuracy is
NO_SIGNAL because the seeds learn the facts at different steps (seeds 1 and 4 reach accuracy 1.0 at step 720, seeds 2
and 3 are still near chance), so the seed spread is 0.86 of the ladder spread against the 0.33 limit. Three tests,
three different verdicts. Seed-sensitive details can move with thread count; the tests assert only robust properties.

usage: dry_run_toy_v1.py --out-dir DIR [--items 1200 --steps 80,240,720 --reps 2000]
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.t64_quality.eval_instrument_v1 import calibrate as C, nll_dump as N, public_sets as S
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid

ALPHABET = "abcdefghijklmnopqrstuvwxyz ?:.\n"  # 31 symbols -> ids 1..31; id 0 is EOS
SYL = ["ba", "ko", "ri", "mu", "te", "sa", "no", "li"]
OBJECTS = [a + b for a in SYL for b in SYL][:40]
COLORS = ["red", "blue", "green", "gold", "pink", "gray", "black", "white"]
CODES = ["zork", "blip", "quax", "fnarp", "wumb", "glarb", "snee", "dright"]
BATCH, SEQ = 16, 64
CPU = torch.device("cpu")


class ToyTok:
    def encode(self, text, add_special_tokens=False):
        class R:
            pass
        r = R()
        r.ids = [1 + (ALPHABET.index(c) if c in ALPHABET else ALPHABET.index(" ")) for c in text.lower()]
        return r


def toy_config() -> T64CSConfig:
    return T64CSConfig(vocab_size=32, d_model=64, n_heads=4, n_kv_heads=2, head_dim=16, max_seq_len=128,
                       n_physical_layers=2, loops=1, shared_ffn_hidden=128, use_moe=False, use_engram=False)


def make_items(n: int, seed: int = 7) -> dict[str, list[dict]]:
    rng = np.random.default_rng(seed)
    color_of = {o: COLORS[i % len(COLORS)] for i, o in enumerate(OBJECTS)}
    sets = {"arc_easy": [], "csqa": []}
    for name in sets:
        for i in range(n):
            obj = OBJECTS[rng.integers(len(OBJECTS))]
            if name == "arc_easy":
                gold_text = color_of[obj]
                others = [c for c in COLORS if c != gold_text]
                choices = [gold_text] + [others[j] for j in rng.permutation(len(others))[:3]]
                ctx = f"Question: what color is the {obj}?\nAnswer:"
            else:
                choices = [CODES[j] for j in rng.permutation(len(CODES))[:4]]
                ctx = f"Question: what is the code of the {obj}?\nAnswer:"
                gold_text = None
            order = rng.permutation(4)
            choices = [choices[j] for j in order]
            gold = choices.index(gold_text) if gold_text else int(rng.integers(4))
            iid = f"{name}/{i:04d}"
            sets[name].append({"id": iid, "set": name, "source": name, "category": name, "stem": ctx, "context": ctx,
                               "choices": choices, "gold": gold, "answer": choices[gold], "view": S.view_of(iid)})
    return sets


def corpus_lines(rng: np.random.Generator) -> str:
    obj = OBJECTS[rng.integers(len(OBJECTS))]
    if rng.integers(2):
        return f"question: what color is the {obj}?\nanswer: {COLORS[OBJECTS.index(obj) % len(COLORS)]}\n"
    return f"question: what is the code of the {obj}?\nanswer: {CODES[rng.integers(len(CODES))]}\n"


def batch(rng: np.random.Generator, tok: ToyTok) -> torch.Tensor:
    rows = []
    for _ in range(BATCH):
        text = ""
        while len(text) < SEQ:
            text += corpus_lines(rng)
        rows.append([0] + tok.encode(text).ids[:SEQ])
    return torch.tensor(rows, dtype=torch.long)


def train(seed: int, snap_steps: list[int], tok: ToyTok) -> dict[int, dict]:
    torch.manual_seed(seed)
    model = T64CSHybrid(toy_config())
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=0.0)
    rng = np.random.default_rng(1000 + seed)
    snaps = {}
    if 0 in snap_steps:
        snaps[0] = copy.deepcopy(model.state_dict())
    model.train()
    for step in range(1, max(snap_steps) + 1):
        x = batch(rng, tok)
        out = model(x[:, :-1])
        logits = (out[0] if isinstance(out, tuple) else out).float()
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in snap_steps:
            snaps[step] = copy.deepcopy(model.state_dict())
    return snaps


def score_and_dump(state: dict, label: str, sets: dict[str, list[dict]], set_sha: dict[str, str], tok: ToyTok,
                   out_dir: Path) -> dict[str, str]:
    model = T64CSHybrid(toy_config())
    model.load_state_dict(state)
    model.eval()
    paths = {}
    for name, items in sets.items():
        rows = N.score_choices(model, tok, 0, items, CPU, 64)
        p = out_dir / label / f"{name}.items.jsonl"
        N.write_items(p, {"set": name, "set_sha256": set_sha[name], "label": label, "n_rows": len(rows),
                          "toy": True}, rows)
        paths[name] = str(p)
    return paths


def run(out_dir: Path, n_items: int = 1200, steps: tuple[int, ...] = (80, 240, 720), n_seeds: int = 4,
        reps: int = 2000, view: str = "calibration") -> dict:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = ToyTok()
    sets = make_items(n_items)
    set_sha = {n: hashlib.sha256(S.dumps_items(i)).hexdigest() for n, i in sets.items()}
    snap_steps = [0, *steps]
    base = train(0, snap_steps, tok)
    ladder = []
    for st in snap_steps:
        label = f"toy_s0_step{st}"
        ladder.append({"label": label, "tokens": st * BATCH * SEQ, "run": "toy_s0",
                       "items": score_and_dump(base[st], label, sets, set_sha, tok, out_dir)})
    seeds = []
    for sd in range(1, n_seeds + 1):
        final = train(sd, [steps[-1]], tok)[steps[-1]]
        label = f"toy_seed{sd}_step{steps[-1]}"
        seeds.append({"label": label, "items": score_and_dump(final, label, sets, set_sha, tok, out_dir)})
    spec = {"ladder": ladder, "seeds": seeds, "evals": sorted(sets)}
    (out_dir / "spec.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    report = C.calibrate(spec, view=view, reps=reps, seed=0)
    report["toy"] = {"note": "TOY CPU dry run of the pipeline, not a Tensor64 result", "items_per_set": n_items,
                     "steps": list(snap_steps), "seconds": round(time.time() - t0, 1)}
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--items", type=int, default=1200)
    ap.add_argument("--steps", default="80,240,720")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--view", default="calibration")
    a = ap.parse_args()
    rep = run(a.out_dir, a.items, tuple(int(s) for s in a.steps.split(",")), a.seeds, a.reps, a.view)
    print(C.render(rep))
    print(f"toy dry run took {rep['toy']['seconds']} s; files in {a.out_dir}")


if __name__ == "__main__":
    main()
