"""Audit byte-boundary refinement of the actual LFM3 tokenizer arms on saved text.

A large token is refinable in one occurrence only if both endpoints appear
in the small tokenizer. This tests a necessary structural condition, not
equality of next-token events, distributions, or standalone encodings.
"""
import argparse
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer, __version__

from .flat_projection_audit import byte_vocab, starts
from .prefix_tok import build_prefix

LABELS = ("teacher", "matched8k", "prefix2k", "prefix4k", "matched2k", "matched4k")
VARIANTS = LABELS[2:]
PARENTS = LABELS[:2]
WITNESS = "'..\n"  # constructed punctuation/newline example, not a corpus excerpt


def encode(text, raw, tok, vocab):
    ids = tok.encode(text, add_special_tokens=False).ids
    return ids, starts(ids, vocab, raw) + [len(raw)]


class Pair:
    def __init__(self):
        self.positions = self.missing = self.docs = self.refinable = 0
        self.expansions = {}
        self.ambiguous = set()

    def add(self, parent, child):
        pids, pb = parent
        cids, cb = child
        at = {o: i for i, o in enumerate(cb)}
        missing = sum(o not in at for o in pb[:-1])
        self.positions += len(pids)
        self.missing += missing
        self.docs += bool(missing)
        for token, start, end in zip(pids, pb[:-1], pb[1:], strict=True):
            if start not in at or end not in at:
                continue
            ids = tuple(cids[at[start]:at[end]])
            if self.expansions.setdefault(token, ids) != ids:
                self.ambiguous.add(token)
            self.refinable += 1

    def summary(self):
        return dict(parent_positions=self.positions, missing_parent_starts=self.missing,
                    docs_with_crossing=self.docs, fully_refinable_occurrences=self.refinable,
                    refined_parent_types=len(self.expansions),
                    parent_types_with_multiple_observed_expansions=len(self.ambiguous))


def audit(docs, paths):
    assets = {}
    configs = {}
    hashes = {}
    for label, path in zip(LABELS, paths, strict=True):
        raw = path.read_bytes()
        hashes[label] = hashlib.sha256(raw).hexdigest()
        configs[label] = json.loads(raw)
        assets[label] = (Tokenizer.from_str(raw.decode("utf8")), byte_vocab(configs[label]))
    prefix_merges = {}
    for label, size in (("prefix2k", 2048), ("prefix4k", 4096)):
        rebuilt, k = build_prefix(configs["matched8k"], size)
        if rebuilt != configs[label]:
            raise ValueError(f"{label} is not the expected rank-prefix build from matched8k")
        prefix_merges[label] = dict(before_filter=k, after_filter=len(rebuilt["model"]["merges"]))

    def encode_all(text):
        raw = text.encode("utf8")
        return {label: encode(text, raw, tok, vocab) for label, (tok, vocab) in assets.items()}

    pairs = {(a, b): Pair() for a in PARENTS for b in VARIANTS}
    n = 0
    data = docs.read_bytes()
    for line in data.splitlines():
        encoded = encode_all(json.loads(line)["text"])
        for (a, b), pair in pairs.items():
            pair.add(encoded[a], encoded[b])
        n += 1
    if not n:
        raise ValueError("empty corpus")
    w = encode_all(WITNESS)
    missing = sorted(set(w["teacher"][1]) - set(w["prefix2k"][1]))
    if missing != [2] or sorted(set(w["teacher"][1]) - set(w["prefix4k"][1])) != missing:
        raise ValueError("pinned punctuation witness changed")
    return dict(source_sha256=hashlib.sha256(data).hexdigest(), documents=n,
                tokenizer_sha256=hashes, tokenizers_version=__version__,
                rank_prefix_merges=prefix_merges,
                pairs={f"{a}->{b}": pair.summary() for (a, b), pair in pairs.items()},
                synthetic_witness=dict(text=WITNESS, teacher_starts=w["teacher"][1][:-1],
                                       prefix2k_starts=w["prefix2k"][1][:-1],
                                       prefix4k_starts=w["prefix4k"][1][:-1],
                                       missing_teacher_starts=missing))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--docs", required=True, type=Path)
    for label in LABELS:
        ap.add_argument("--" + label, required=True, type=Path)
    args = ap.parse_args()
    print(json.dumps(audit(args.docs, [getattr(args, label) for label in LABELS]), indent=2))


if __name__ == "__main__":
    main()
