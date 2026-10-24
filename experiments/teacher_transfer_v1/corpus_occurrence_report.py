#!/usr/bin/env python3
"""CPU-only aggregate occurrence study, never calls a model or writes Private inputs.

Occurrence fractions on gold-tokenised text are NOT softmax probability mass.
"""
from __future__ import annotations

import argparse
from collections import Counter
import itertools
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from teacher_p1_map import build_p1 as build_bpe_p1
from teacher_sp_p1_map import build_p1 as build_sp_p1, sp_piece_bytes
from span_fixtures import emitted_bytes
from tt_common import read_jsonl_texts, sha256_file, token_bytes


def analyze(texts: list[str], teacher: Tokenizer, student: Tokenizer, projection: np.ndarray, kind: str):
    added = set(teacher.get_added_tokens_decoder())
    sb = {token_bytes(s) for s, i in student.get_vocab().items()
          if i not in student.get_added_tokens_decoder() and token_bytes(s) is not None}
    tally = Counter()
    for text in texts:
        tid = teacher.encode(text, add_special_tokens=False).ids
        sid = student.encode(text, add_special_tokens=False).ids
        tb = emitted_bytes(teacher, kind, tid)
        ss = emitted_bytes(student, "bytelevel", sid)
        if b"".join(tb) != text.encode("utf8") or b"".join(ss) != text.encode("utf8"):
            tally["roundtrip_failed_documents"] += 1
            continue
        te = set(itertools.accumulate(map(len, tb)))
        se = list(itertools.accumulate(map(len, ss)))
        tally["documents"] += 1
        tally["teacher_occurrences"] += len(tid)
        tally["student_occurrences"] += len(sid)
        tally["student_aligned_ends"] += sum(e in te for e in se)
        for token, raw in zip(tid, tb):
            exact_excluded = raw not in sb or token in added
            adapter_excluded = token < 0 or token >= projection.size or projection[token] < 0
            if exact_excluded:
                tally["exact_string_excluded_occurrences"] += 1
            if exact_excluded and not adapter_excluded:
                tally["nonexact_occurrences_recovered_by_first_piece"] += 1
            if adapter_excluded and not exact_excluded:
                tally["exact_byte_occurrences_rejected_by_adapter"] += 1
            if adapter_excluded:
                tally["adapter_excluded_occurrences"] += 1
                if token in added:
                    tally["adapter_excluded_control_occurrences"] += 1
                elif kind == "sp" and sp_piece_bytes(teacher.id_to_token(token))[0] is None:
                    tally["adapter_excluded_partial_piece_occurrences"] += 1
                else:
                    tally["adapter_excluded_other_occurrences"] += 1
    n = tally["teacher_occurrences"]
    assert n > 0, "no valid corpus records"
    return dict(**tally, exact_string_excluded_fraction=tally["exact_string_excluded_occurrences"]/n,
                adapter_excluded_fraction=tally["adapter_excluded_occurrences"]/n,
                first_piece_recovers_occurrence_fraction=tally["nonexact_occurrences_recovered_by_first_piece"]/n,
                exact_byte_rejected_occurrence_fraction=tally["exact_byte_occurrences_rejected_by_adapter"]/n,
                student_boundary_alignment_fraction=tally["student_aligned_ends"]/tally["student_occurrences"],
                warning="occurrence mass on corpus, NOT teacher predicted probability mass or exact string marginalisation")


def run(corpus: Path, teachers: dict[str, Path], students: dict[str, Path]) -> dict:
    texts = read_jsonl_texts(corpus)
    output = dict(schema="xtok-corpus-occurrence-v1", corpus_sha256=sha256_file(corpus),
                  input_documents=len(texts), input_bytes=sum(len(s.encode("utf8")) for s in texts),
                  method="token-string P1 occurrence vs exact-string occurrence, NOT probability mass or marginalisation",
                  rows={})
    for tname, tp in teachers.items():
        tok = Tokenizer.from_file(str(tp))
        kind = "sp" if tname.lower().startswith("gemma") else "bytelevel"
        for sname, sp in students.items():
            st = Tokenizer.from_file(str(sp))
            if kind == "sp":
                projection, meta = build_sp_p1(sp, tp, tok.get_vocab_size())
            else:
                # Keep frozen policies and output-head width (padded Qwen logits).
                dim = 248320 if tname.lower().startswith("qwen") else tok.get_vocab_size()
                pairs = {2: 0} if tname.lower().startswith("nemotron") else {}
                projection, meta = build_bpe_p1(sp, tp, dim, pairs)
            stats = analyze(texts, tok, st, projection, kind)
            stats.update(teacher_tokenizer_sha256=sha256_file(tp), student_tokenizer_sha256=sha256_file(sp),
                         projection_sha256=meta["projection_sha256"], projection_mapped_rows=meta["mapped_rows"],
                         logits_dim=meta["logits_dim"], map_policy=meta["policy"])
            output["rows"][tname + "/" + sname] = stats
            print(tname, sname, "adapter-excluded", round(stats["adapter_excluded_fraction"], 6),
                  "exact-string excluded", round(stats["exact_string_excluded_fraction"], 6), flush=True)
    return output


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--teacher", action="append", required=True)
    ap.add_argument("--student", action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    split = lambda xs: {k: Path(v) for k, v in (s.split("=", 1) for s in xs)}
    result = run(a.corpus, split(a.teacher), split(a.student))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
