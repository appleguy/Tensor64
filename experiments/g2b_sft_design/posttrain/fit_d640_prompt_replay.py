"""Compare packing and isolated length buckets for the offline D640 replay frames."""
import argparse
from bisect import bisect_left, insort
from collections import Counter, defaultdict
import json
from pathlib import Path

from experiments.g2b_sft_design import sft_open
from experiments.g2b_sft_design.posttrain.audit_d640_packed_prompt_context import digest
from experiments.g2b_sft_design.posttrain.plan_d640_prompt_replay import frames
from experiments.g2b_sft_design.templates import ASSISTANT, load_tokenizer

SEQ = 512
BUCKETS = (64, 128, 256, 512)
HOLDOUT = .02


def best_fit_decreasing(lengths, seq):
    """Return counts of segments in best-fit bins; no trainer schedule is implied."""
    slots = defaultdict(list)
    available = []
    for length in sorted(lengths, reverse=True):
        if not 0 < length <= seq:
            raise ValueError("invalid frame length")
        j = bisect_left(available, length)
        if j < len(available):
            free = available[j]
            used_segments = slots[free].pop()
            if not slots[free]:
                available.pop(j)
        else:
            free, used_segments = seq, 0
        rest = free - length
        if rest and not slots[rest]:
            insort(available, rest)
        slots[rest].append(used_segments + 1)
    return dict(sorted(Counter(n for counts in slots.values() for n in counts).items()))


def summarize(lengths, seq, buckets):
    if not buckets or tuple(sorted(set(buckets))) != buckets or buckets[-1] != seq:
        raise ValueError("invalid bucket definitions")
    fit = best_fit_decreasing(lengths, seq)
    n = sum(fit.values())
    total = sum(lengths)
    if sum(k*v for k, v in fit.items()) != len(lengths) or not total <= n * seq:
        raise ValueError("packing accounting mismatch")
    rows = Counter(buckets[bisect_left(buckets, l)] for l in lengths)
    return dict(
        frames=len(lengths), used_positions=total, separate_fixed_positions=len(lengths)*seq,
        ideal_window_count_lower_bound=max((total+seq-1)//seq, sum(l > seq//2 for l in lengths)),
        segmented_windows=n, segmented_positions=n*seq, joins_requiring_reset=len(lengths)-n,
        segmented_window_segment_histogram=fit,
        isolated_rows_by_bucket=dict(sorted(rows.items())),
        isolated_bucket_positions=sum(l*n for l, n in rows.items()),
    )


def audit_split(docs, history):
    lengths = []
    for doc in docs:
        prefix = doc["x"].index(ASSISTANT) + 1
        if prefix > SEQ:
            raise ValueError("prompt alone exceeds window")
        lengths.extend(len(f.coords) for f in frames(len(doc["x"]), prefix, SEQ, history))
    return summarize(lengths, SEQ, BUCKETS)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("records", type=Path)
    p.add_argument("tokenizer", type=Path)
    args = p.parse_args()
    docs = sft_open.load_documents(args.records, load_tokenizer(args.tokenizer), objective="instruction")
    train, val = sft_open.split(docs, HOLDOUT)
    print(json.dumps(dict(
        scope="offline static extents, no trainer schedule, throughput, or parity claim",
        records_sha256=digest(args.records), tokenizer_sha256=digest(args.tokenizer),
        packer_sha256=digest(Path(sft_open.__file__)), seq=SEQ, holdout_frac=HOLDOUT,
        trials={h: dict(train=audit_split(train, h), validation=audit_split(val, h))
                for h in (32, 64, 128)},
    ), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
