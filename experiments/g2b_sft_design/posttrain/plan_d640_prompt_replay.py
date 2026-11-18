"""Offline accounting for isolated SFT windows replaying the exact user prefix.

No trainer hookup: late response positions have a gap in their original
context, and reset/cache/position semantics are explicitly unqualified.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path

from experiments.g2b_sft_design import sft_open
from experiments.g2b_sft_design.posttrain.audit_d640_packed_prompt_context import digest
from experiments.g2b_sft_design.templates import ASSISTANT, BOS, EOS, EOT, IGNORE, USER, load_tokenizer


@dataclass(frozen=True)
class Frame:
    coords: tuple[int, ...]
    first_new: int

    def materialize(self, doc):
        return ([doc["x"][i] for i in self.coords],
                [doc["y"][i] if i >= self.first_new else IGNORE for i in self.coords])


def frames(length, prefix_len, seq, history):
    if not (0 < prefix_len <= length and seq > 0 and history >= 0):
        raise ValueError("invalid frame geometry")
    yield Frame(tuple(range(min(length, seq))), 0)
    start = seq
    while start < length:
        recent = max(prefix_len, start - history)
        carry = prefix_len + start - recent
        if carry >= seq:
            raise ValueError("prompt and retained response history leave no new position")
        end = min(length, start + seq - carry)
        yield Frame(tuple(range(prefix_len)) + tuple(range(recent, end)), start)
        start = end


def audit_split(docs, seq, history):
    counts = Counter(infeasible_documents=0, infeasible_labels=0, infeasible_eos=0)
    for doc in docs:
        x, y = doc["x"], doc["y"]
        a = x.index(ASSISTANT)
        if (x[:2] != [BOS, USER] or a < 4 or x[a-1] != EOT or len(x) != len(y)
                or y[-1] not in (EOS, IGNORE) or EOS in y[:-1]
                or any(label != IGNORE for label in y[:a])):
            raise ValueError("not an instruction/assistant record")
        expected = [(i, label) for i, label in enumerate(y) if label != IGNORE]
        counts.update(documents=1, original_labels=len(expected), original_eos=int(y[-1] == EOS))
        if a+1 > seq or (len(x) > seq and a+1+history >= seq):
            counts.update(infeasible_documents=1, infeasible_labels=len(expected),
                          infeasible_eos=int(y[-1] == EOS))
            continue
        got = []
        for f in frames(len(x), a+1, seq, history):
            xx, yy = f.materialize(doc)
            if len(xx) > seq or not (f.coords[:a+1] == tuple(range(a+1))):
                raise ValueError("frame loses prompt")
            got.extend((i, label) for i, label in zip(f.coords, yy, strict=True) if label != IGNORE)
            clipped = f.coords[-1]+1 > len(f.coords)
            counts.update(frames=1, positions=len(xx), masked_replay_positions=sum(i < f.first_new for i in f.coords),
                          frames_with_discontinuous_response_context=clipped,
                          labels_with_discontinuous_response_context=sum(l != IGNORE for l in yy) if clipped else 0)
        if got != expected:
            raise ValueError("lost or duplicated supervision")
        counts.update(verified_labels=len(got), verified_eos=int(y[-1] == EOS))
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("tokenizer", type=Path)
    args = parser.parse_args()
    docs = sft_open.load_documents(args.records, load_tokenizer(args.tokenizer), objective="instruction")
    train, val = sft_open.split(docs, .02)
    print(json.dumps(dict(
        scope="offline no-cross-record frame plan; not unchanged causal context or training admission",
        records_sha256=digest(args.records), tokenizer_sha256=digest(args.tokenizer),
        packer_sha256=digest(Path(sft_open.__file__)), seq=512, holdout_frac=.02,
        trials={h: dict(train=audit_split(train, 512, h), validation=audit_split(val, 512, h))
                for h in (32, 64, 128)},
    ), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
