#!/usr/bin/env python3
"""Synthetic six-token TV example anchored to real teacher vocab IDs; zero model calls."""
import argparse
import json
from pathlib import Path

from tokenizers import Tokenizer
from soft_label_mass import toy_comparison
from tokenizer_compat_v3 import sp_bytes
from tt_common import token_bytes, sha256_file

WORDS = (b"a", b"ab", b"abc", b"b", b"bc", b"c")


def generate(teachers):
    result = {"schema": "xtok-toy-mass-v1",
              "meaning": "synthetic fixed probabilities, not teacher logits; single-token boundary first-piece exactness",
              "rows": {}}
    for name, path in teachers.items():
        tok = Tokenizer.from_file(str(path))
        added = set(tok.get_added_tokens_decoder())
        decode = sp_bytes if name.lower().startswith("gemma") else token_bytes
        lookup = {}
        for raw, tid in tok.get_vocab().items():
            b = decode(raw)
            if tid not in added and b in WORDS:
                lookup[b] = tid
        chosen = [lookup[word] for word in WORDS]
        data = toy_comparison(chosen)
        data.update(teacher_tokenizer_sha256=sha256_file(path),
                    pieces=[word.decode("ascii") for word in WORDS])
        result["rows"][name] = data
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    teachers = {label: Path(p) for label, p in (s.split("=", 1) for s in a.teacher)}
    data = generate(teachers)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    for k, r in data["rows"].items():
        print(k, "P1 boundary TV", r["p1_vs_exact_full_sequence_boundary_tv"],
              "top3 boundary TV", r["top3_vs_exact_boundary_tv"],
              "P1 vs exact IID string-prefix TV after a",
              r["reused_boundary_p1_vs_exact_full_sequence_after_a_tv"],
              "continuation-only vs exact IID TV after a",
              r["continuation_only_vs_exact_full_sequence_after_a_tv"], flush=True)


if __name__ == "__main__":
    main()
