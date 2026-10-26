#!/usr/bin/env python3
"""Student-vocabulary to teacher-vocabulary row map (CPU only, no weights, aggregates only).

For each student token (a byte-level BPE string) say whether it is an exact teacher vocabulary entry (its embedding row can be
SELECTED from the teacher table) or, if not, how many teacher tokens its bytes split into (its row would have to be AVERAGED or
learned). Also reports whether student id == teacher id (a bare copy of the id) and which student ids are special tokens.
This is the measurement behind the embedding/head initialisation arms of a teacher-derived student tokenizer; it says nothing
about quality. Usage: student_teacher_vocab_map.py --teacher TOK.json --student A.json [B.json ...] --out result.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer


def classify(student: Tokenizer, teacher: Tokenizer) -> dict:
    """Per student vocab entry: exact teacher entry, or number of teacher tokens its byte-level string splits into."""
    s_vocab = student.get_vocab(with_added_tokens=False)
    specials = {t.content for t in student.get_added_tokens_decoder().values() if t.special} if hasattr(
        student, "get_added_tokens_decoder") else set()
    exact = id_equal = 0
    split_hist: Counter = Counter()
    for tok, sid in s_vocab.items():
        tid = teacher.token_to_id(tok)
        if tid is not None:
            exact += 1
            id_equal += int(tid == sid)
        else:
            split_hist[len(teacher.model.tokenize(tok))] += 1
    n = len(s_vocab)
    return {"student_vocab_without_added": n, "added_tokens": len(student.get_vocab(with_added_tokens=True)) - n,
            "exact_teacher_entries": exact, "exact_share": exact / n, "id_equal_to_teacher_id": id_equal,
            "not_exact": n - exact, "not_exact_split_into_k_teacher_tokens": {str(k): v for k, v in sorted(split_hist.items())},
            "special_contents": sorted(specials)}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", type=Path, required=True)
    ap.add_argument("--student", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    teacher = Tokenizer.from_file(str(a.teacher))
    res = {"teacher": {"path": str(a.teacher), "sha256": sha(a.teacher), "vocab": teacher.get_vocab_size(with_added_tokens=False)},
           "students": {}}
    for p in a.student:
        res["students"][p.name] = {"sha256": sha(p), **classify(Tokenizer.from_file(str(p)), teacher)}
    a.out.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: {x: v[x] for x in ("exact_share", "not_exact", "id_equal_to_teacher_id")} for k, v in res["students"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
