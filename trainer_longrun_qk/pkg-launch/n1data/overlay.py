# Claude Sonnet 5.6 (tensor64-training-infra).
"""Rows that replace part of the last updates of a run (chat, facts), in the trainer's splice format."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .corpus import GLOBAL_ROWS as ROWS_PER_STEP
from .megatron import MegatronRows, build_dataset, checked_options


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def whole_rows(prefix, tokenizer, keep_prompt=0.1, seed=20261226):
    """One pass of whole documents (no cuts), one best-fit bin per row, answers weighted up.

    Targets after "\\nAssistant:" up to and including the newline of the next "\\nUser:" are answers. A random
    keep_prompt share of the other (prompt) targets keeps weight 1, the rest get 0 and their weight moves to the
    row's answer targets, so each row's weight sum is unchanged. EOS stays 1.
    """
    import binpacking
    from megatron.core.datasets.indexed_dataset import IndexedDataset
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tokenizer))
    asst, user = (tok.encode(m, add_special_tokens=False).ids for m in ("\nAssistant:", "\nUser:"))
    ds = IndexedDataset(str(prefix))
    lengths = np.array(ds.sequence_lengths, dtype=np.int64)
    if lengths.max() > 512:
        raise ValueError("a document is longer than the row")
    bins = [list(b) for b in binpacking.to_constant_volume(dict(enumerate(lengths.tolist())), 512)]
    if sorted(i for b in bins for i in b) != list(range(lengths.size)):
        raise RuntimeError("bins do not hold every document exactly once")
    out = np.zeros((len(bins), 5, 512), dtype=np.int16)
    rng = np.random.default_rng(seed)
    stats = dict(rows=len(bins), documents=int(lengths.size), turns=0, prompt_targets=0, prompt_kept=0,
                 answer_targets=0, max_weight=1)
    for row, members in enumerate(bins):
        docs = [np.asarray(ds[i]).tolist() for i in members]
        stream = sum(docs, [])
        used = len(stream) - 1
        if len(stream) > 512:
            raise RuntimeError("bin exceeds the row")
        x, y, seg, pos, mask = out[row]
        x[:used], y[:used] = stream[:-1], stream[1:]
        start = np.zeros(512, dtype=bool)
        start[0] = True
        start[1:] = x[:-1] == 0
        col = np.arange(512)
        seg[:] = start.cumsum() - 1
        pos[:] = col - np.maximum.accumulate(np.where(start, col, 0))
        mask[:] = x > 0
        seg[x == 0], pos[x == 0] = -1, 0
        is_answer = np.zeros(512, dtype=bool)
        at = 0
        for doc in docs:
            if doc[-1] != 0 or 0 in doc[:-1]:
                raise ValueError(f"row {row}: a document must end on its only EOS")
            inside, turns, i = False, 0, 0
            while i < len(doc) - 1:
                if doc[i:i + len(asst)] == asst:
                    inside, turns, i = True, turns + 1, i + len(asst)
                    continue
                if inside:
                    is_answer[at + i - 1] = True   # target j predicts stream[j + 1]
                    if doc[i:i + len(user)] == user:
                        inside = False
                i += 1
            if not turns:
                raise ValueError(f"row {row}: a document without an answer")
            stats["turns"] += turns
            at += len(doc)
        live = mask == 1
        ask = np.flatnonzero(live & ~is_answer & (y != 0))
        good = np.flatnonzero(live & is_answer & (y != 0))
        total = int(mask.sum())
        drop = ask[rng.random(ask.size) >= keep_prompt]
        q, extra = divmod(int(drop.size), good.size)
        mask[drop] = 0
        mask[good] += q
        mask[good[:extra]] += 1
        if int(mask.sum()) != total:
            raise RuntimeError("row weight sum changed")
        stats["prompt_targets"] += int(ask.size)
        stats["prompt_kept"] += int(ask.size - drop.size)
        stats["answer_targets"] += int(good.size)
        stats["max_weight"] = max(stats["max_weight"], int(mask.max()))
    return out, stats


def build(base, resolved, sources, tail, output, cache, whole=None):
    """sources: {name: (prefix, rows)}; whole: {name: (planes, stats, prefix)} from whole_rows. Returns the splice spec for resolved["data"]["splice"]."""
    info = resolved["data"]
    total = resolved["updates"] * ROWS_PER_STEP
    start = total - tail * ROWS_PER_STEP
    whole = whole or {}
    count = sum(n for _, n in sources.values()) + sum(len(p) for p, _, _ in whole.values())
    if not (0 < tail <= resolved["updates"] and 0 < count <= tail * ROWS_PER_STEP):
        raise ValueError("overlay does not fit in the last updates")
    seed = info["random_seed"]
    planes = []
    for name, (prefix, rows) in sorted(sources.items()):
        dataset = build_dataset([Path(prefix)], [rows], cache=cache/name, seed=seed, options=checked_options(info["megatron"]))
        planes.append(MegatronRows(dataset, rows)[:])
    planes += [p for _, (p, _, _) in sorted(whole.items())]
    rng = np.random.default_rng([seed, start, count])
    planes = np.concatenate(planes)[rng.permutation(count)]
    positions = np.sort(rng.choice(total - start, count, replace=False)).astype(np.int64) + start
    output.mkdir()
    np.save(output/"planes.npy", planes)
    np.save(output/"positions.npy", positions)
    splice = dict(base=str(base), base_manifest_sha=sha(base/"manifest.json"), overlay=str(output),
                  overlay_sha256=sha(output/"planes.npy"), positions_sha256=sha(output/"positions.npy"), start_row=start)
    (output/"splice.json").write_text(json.dumps(splice, sort_keys=True, indent=2)+"\n")
    record = dict(tail_updates=tail, rows={k: n for k, (_, n) in sources.items()}, tail_share=count/(tail*ROWS_PER_STEP),
                  sources={k: dict(prefix=str(p), bin_sha256=sha(str(p)+".bin"), idx_sha256=sha(str(p)+".idx")) for k, (p, _) in sources.items()})
    for name, (p, stats, prefix) in whole.items():
        record["rows"][name] = len(p)
        record["sources"][name] = dict(prefix=str(prefix), bin_sha256=sha(str(prefix)+".bin"), idx_sha256=sha(str(prefix)+".idx"), whole=stats)
    (output/"overlay.json").write_text(json.dumps(record, sort_keys=True, indent=2)+"\n")
    return splice


if __name__ == "__main__":
    import tempfile
    p = argparse.ArgumentParser()
    p.add_argument("--arm", type=Path, required=True, help="resolved.json that gives updates, data path, seed and reader options")
    p.add_argument("--updates", type=int, help="the run's total updates, if it differs from --arm")
    p.add_argument("--source", action="append", default=[], help="name=prefix=rows (native windows)")
    p.add_argument("--whole", action="append", default=[], help="name=prefix: every document once, never cut, answers weighted")
    p.add_argument("--tokenizer", type=Path, help="needed by --whole")
    p.add_argument("--tail", type=int, default=4096)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    resolved = json.loads(a.arm.read_text())
    if a.updates:
        resolved["updates"] = a.updates
    sources = {n: (s, int(r)) for n, s, r in (x.split("=") for x in a.source)}
    whole = {}
    for name, prefix in (x.split("=") for x in a.whole):
        whole[name] = (*whole_rows(prefix, a.tokenizer), prefix)
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(build(Path(resolved["data"]["path"]), resolved, sources, a.tail, a.output.resolve(), Path(tmp), whole)))
