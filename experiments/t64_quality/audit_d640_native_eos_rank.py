"""Audit EOS rank on retained native INT4 trajectories, not a sampler sweep."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
import struct

import numpy as np

from experiments.g2b_sft_design.templates import EOS
from experiments.t64_quality.replay_d640_instruction_panel import GATE, GATE_SHA, jsonl, pinned
from experiments.t64_quality.verify_d640_instruction_panel import EOS_AUDIT, EOS_AUDIT_SHA, MODES

RUN_SHA = "1fd2fc92cb487aa37b0211d4a7ca642fc4861ece0b79c89f145d2c176ff645a5"
VOCAB = 8192


def rank(scores, token):
    """One-based rank with ascending ID tie-break, as in the native scan."""
    better = np.count_nonzero(scores > scores[token])
    ties_before = np.count_nonzero(scores[:token] == scores[token])
    return 1 + int(better + ties_before)


def metrics(frames, prompt, ids, cap, mode):
    if (mode not in MODES or not prompt or EOS in prompt or
            not 0 < len(ids) <= cap or len(frames) != len(ids)):
        raise ValueError("incomplete trajectory")
    seen = np.zeros(VOCAB, dtype=bool)
    seen[list(prompt)] = True
    obs = []
    for q, token in zip(frames, ids, strict=True):
        q = q.astype(np.int64)
        scores = q if mode == "greedy" else q * np.where(seen, np.where(q > 0, 100, 169), 130)
        if scores.argmax() != token or (token == EOS and len(obs) != len(ids) - 1):
            raise ValueError("trajectory selection does not match native rule")
        raw, actual = rank(q, EOS), rank(scores, EOS)
        obs.append((raw, actual))
        seen[token] = True
    before_cap = obs[:cap - 1]
    return dict(frames=len(obs), raw_eos_winner_frames=sum(r == 1 for r, a in obs),
                raw_eos_displaced_frames=sum(r == 1 and a > 1 for r, a in obs),
                ranked_eos_promoted_frames=sum(r > 1 and a == 1 for r, a in obs),
                before_cap_raw_eos_winner=any(r == 1 for r, _ in before_cap),
                before_cap_raw_eos_top5=any(r <= 5 for r, _ in before_cap),
                before_cap_raw_eos_top10=any(r <= 10 for r, _ in before_cap),
                before_cap_actual_eos_winner=any(a == 1 for _, a in before_cap),
                cap_last_raw_rank=obs[-1][0] if len(obs) == cap else None,
                cap_last_actual_rank=obs[-1][1] if len(obs) == cap else None)


def summarize(rows):
    out = Counter(trajectories=len(rows))
    for stop, m in rows:
        out[f"stop_{stop}"] += 1
        out.update({k: v for k, v in m.items() if v is not None and not k.startswith("cap_last")})
    cap_only = [m for stop, m in rows if stop == "cap"]
    for k in ("before_cap_raw_eos_winner", "before_cap_raw_eos_top5", "before_cap_raw_eos_top10"):
        out[f"cap_only_{k}"] = sum(m[k] for m in cap_only)
    return dict(out, cap_only_final_median_raw_eos_rank=median(
        m["cap_last_raw_rank"] for m in cap_only) if cap_only else None,
        cap_only_final_median_actual_eos_rank=median(
        m["cap_last_actual_rank"] for m in cap_only) if cap_only else None)


def audit(run):
    path = run / "receipt.json"
    for p, sha in ((path, RUN_SHA), (GATE, GATE_SHA), (EOS_AUDIT, EOS_AUDIT_SHA)):
        pinned(p, sha)
    groups = {"fixed95": None, "coherence20": {r["id"] for r in jsonl(GATE)},
              "dedicated_eos15": set(json.loads(EOS_AUDIT.read_text())["arms"]["base"]["dedicated_non_eos_ids"])}
    src = json.loads(path.read_text())
    by_mode = {mode: {} for mode in MODES}
    for r in src["rows"]:
        mode = r["mode"]
        d = run / f'{r["index"]:03d}-{mode}'
        wire, tr, q6 = (d / name for name in ("prompt.bin", "trace.txt", "logits.q6"))
        for p, key in ((wire, "prompt"), (tr, "trace"), (q6, "q6")):
            pinned(p, r[f"{key}_sha256"])
        data = wire.read_bytes()
        magic, n, cap, m = struct.unpack_from(">8sIII", data)
        if (magic, n, cap, m) != (b"T64PRM02", r["prompt_tokens"], r["cap"], MODES.index(mode)):
            raise ValueError("prompt header drift")
        prompt = struct.unpack_from(f">{n}H", data, 20)
        ids = [int(line.split()[2]) for line in tr.read_text().splitlines()]
        frames = np.fromfile(q6, dtype=">i4").reshape(-1, VOCAB)
        if len(ids) != r["n_tokens"] or r["id"] in by_mode[mode]:
            raise ValueError("trace length or join drift")
        stop = r["stop"]
        if (stop == "eos") != (ids[-1] == EOS) or (stop == "cap" and len(ids) != cap):
            raise ValueError("stop binding drift")
        by_mode[mode][r["id"]] = (stop, metrics(frames, prompt, ids, cap, mode))
    return dict(source_run_receipt_sha256=RUN_SHA, checkpoint_sha256=src["checkpoint_sha256"],
                tokenizer_sha256=src["tokenizer_sha256"], eos_subset_sha256=EOS_AUDIT_SHA,
                panels={panel:{mode: summarize([m for i, m in rows.items()
                        if members is None or i in members]) for mode, rows in by_mode.items()}
                        for panel, members in groups.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    print(json.dumps(audit(p.parse_args().run), indent=2, sort_keys=True))
