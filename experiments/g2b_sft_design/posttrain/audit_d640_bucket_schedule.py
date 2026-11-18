"""Exact archive-fit geometry with invariant optimizer update or microbatch membership."""
import argparse
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import random

from experiments.g2b_sft_design import sft_open
from experiments.g2b_sft_design.posttrain.audit_d640_packed_prompt_context import digest
from experiments.g2b_sft_design.posttrain.fit_d640_prompt_replay import BUCKETS, HOLDOUT, SEQ
from experiments.g2b_sft_design.posttrain.plan_d640_prompt_replay import frames
from experiments.g2b_sft_design.templates import ASSISTANT, EOS, IGNORE, load_tokenizer

HISTORY = 32
BATCH = 32
SEED = 1997


@dataclass(frozen=True)
class Row:
    index: int
    extent: int
    live: int
    labels: int
    eos: int


def inventory(docs):
    rows = []
    for doc in docs:
        prefix = doc["x"].index(ASSISTANT) + 1
        for frame in frames(len(doc["x"]), prefix, SEQ, HISTORY):
            live = len(frame.coords)
            y = [doc["y"][i] for i in frame.coords if i >= frame.first_new]
            rows.append(Row(len(rows), BUCKETS[bisect_left(BUCKETS, live)], live,
                            sum(t != IGNORE for t in y), y.count(EOS)))
    return rows


def audit(groups, *, batch, micro):
    if not 0 < micro <= batch or batch % micro:
        raise ValueError("microbatch must evenly divide the update")
    updates = 0
    arms = {arm: Counter() for arm in ("fixed", "same_micro_order", "regrouped_within_update")}
    hist = {arm: Counter() for arm in arms}
    memberships = Counter(changed_ordered_micros=0, changed_micro_row_sets=0)
    denominators = Counter()
    for update in groups:
        if len(update) != batch or len({r.index for r in update}) != batch:
            raise ValueError("not a complete update with distinct replay rows")
        labels = sum(r.labels for r in update)
        if labels == 0:
            raise ValueError("no CE targets in a complete update")
        updates += 1
        denominators.update(labels=labels, eos=sum(r.eos for r in update),
                            real_positions=sum(r.live for r in update))
        # With common row extents and fixed micro width, contiguous sorted chunks
        # minimize the sum of chunk maxima. Only this arm alters dispatch cohorts.
        sorted_update = sorted(update, key=lambda r: r.extent)
        base_sets = {frozenset(row.index for row in update[i:i+micro])
                     for i in range(0, batch, micro)}
        for i in range(0, batch, micro):
            base, regrouped = update[i:i+micro], sorted_update[i:i+micro]
            memberships["changed_ordered_micros"] += base != regrouped
            memberships["changed_micro_row_sets"] += frozenset(r.index for r in regrouped) not in base_sets
            for arm, mb in zip(arms, (base, base, regrouped), strict=True):
                extent = SEQ if arm == "fixed" else max(r.extent for r in mb)
                hist[arm][extent] += 1
                arms[arm].update(positions=extent * micro, micros=1,
                                 zero_label_micros=int(not any(r.labels for r in mb)))
    return dict(updates=updates, micro=micro, denominators=dict(denominators), regrouping=dict(memberships),
                arms={arm: dict(arms[arm], micros_by_extent=dict(hist[arm])) for arm in arms})


def replay(docs):
    rows = inventory(docs)
    if (sum(r.labels for r in rows) != sum(t != IGNORE for d in docs for t in d["y"])
            or sum(r.eos for r in rows) != sum(d["y"].count(EOS) for d in docs)):
        raise ValueError("frame inventory does not conserve labels and EOS")
    groups = list(sft_open.batches(rows, BATCH, random.Random(SEED)))
    kept = {r.index for group in groups for r in group}
    tail = [r for r in rows if r.index not in kept]
    return dict(rows=len(rows), dropped_tail=dict(rows=len(tail), labels=sum(r.labels for r in tail),
                                                   eos=sum(r.eos for r in tail)),
                micros={m: audit(groups, batch=BATCH, micro=m) for m in (2, 4, 8, 16)})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("records", "tokenizer"):
        p.add_argument(name, type=Path)
        p.add_argument("--"+name+"-sha", required=True)
    a = p.parse_args()
    for name in ("records", "tokenizer"):
        if digest(getattr(a, name)) != getattr(a, name+"_sha"):
            p.exit(2, f"{name} SHA-256 mismatch\n")
    docs = sft_open.load_documents(a.records, load_tokenizer(a.tokenizer), objective="instruction")
    train, _ = sft_open.split(docs, HOLDOUT)
    print(json.dumps(dict(
        scope="offline archived frame geometry, not a historical training replay or admitted schedule",
        records_sha256=a.records_sha, tokenizer_sha256=a.tokenizer_sha,
        loader_sha256=digest(Path(sft_open.__file__)), seed=SEED, seq=SEQ, history=HISTORY,
        holdout_frac=HOLDOUT, batch=BATCH, train=replay(train),
    ), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
