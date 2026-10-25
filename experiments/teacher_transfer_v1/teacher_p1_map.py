#!/usr/bin/env python3
"""Teacher-parametric P1 projection map: teacher id -> student id (-1 = excluded) for any byte-level-BPE teacher.

Generalises the producer of the frozen Qwen map 3e895319... (`p1_map` in Private teacher_landscape_20261023/scripts/
build_tokenizer_design_v1.py = kd_cache_v1.build_projection + policy P1) so the same contract serves another teacher family:
  1. kd_cache_v1.build_projection: each teacher token's bytes -> FIRST student token of the student tokenisation of those bytes
     (exact string match where the student has the token); -1 for non-byte-level strings and ids >= the tokenizer vocab.
  2. Policy P1: every teacher ADDED token (special=true or false) is excluded (-1), except
       a) shared specials: the teacher added token has the same content as the student added token it maps to (Qwen: `<|endoftext|>`);
       b) explicit EOS pairs `--eos-pair TEACHER_ID:STUDENT_ID` (a translated document separator, e.g. Nemotron `</s>`(2) -> student
          `<|endoftext|>`(0), the same translation teacher_cache_packet.py applies to prompts). Both ids must be added tokens.
Output: <out>/<label>.P1_projection.npy (int64 [logits_dim]), <label>.P1_meta.json, SHA256SUMS. The map SHA is the .npy file hash.
Python because the work is the HF `tokenizers` ecosystem plus the existing SubsetMap/kd_cache_v1 code (no Go or Rust equivalent).
No weights, no model call, no GPU.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kd_cache_v1 import build_projection  # noqa: E402
from subset_exact_scorer import build_map  # noqa: E402


def npy_bytes(a: np.ndarray) -> bytes:
    b = io.BytesIO()
    np.save(b, a)
    return b.getvalue()


def build_p1(student_json, teacher_json, logits_dim: int, eos_pairs: dict[int, int] | None = None, *,
             policy: str = "shared-specials-v1"):
    """Source P1. Default preserves historical special-token policy; text-no-added-v1 excludes ALL added ids."""
    if policy not in ("shared-specials-v1", "text-no-added-v1"):
        raise ValueError(f"unknown projection policy: {policy}")
    eos_pairs = dict(eos_pairs or {})
    if policy == "text-no-added-v1" and eos_pairs:
        raise ValueError("text-no-added-v1 forbids EOS pairs; all teacher added IDs are excluded")
    teacher_tok = Tokenizer.from_file(str(teacher_json))
    tsize = teacher_tok.get_vocab_size(with_added_tokens=True)
    if logits_dim < tsize:
        raise ValueError(f"logits_dim {logits_dim} is below the teacher tokenizer size {tsize}: live teacher rows would be dropped silently")
    stud = Tokenizer.from_file(str(student_json))
    m = build_map(student_json, teacher_json, teacher_tok)
    old = build_projection(m, teacher_json, student_json, logits_dim)
    added = {int(k): v.content for k, v in teacher_tok.get_added_tokens_decoder().items()}
    sadd = {int(k): v.content for k, v in stud.get_added_tokens_decoder().items()}
    shared = ({t: int(old[t]) for t, c in added.items()
               if t < logits_dim and old[t] >= 0 and sadd.get(int(old[t])) == c}
              if policy == "shared-specials-v1" else {})
    for t, s in eos_pairs.items():
        if t not in added or s not in sadd:
            raise ValueError(f"eos pair {t}:{s}: both ids must be added tokens (teacher {added.get(t)!r}, student {sadd.get(s)!r})")
        if t >= logits_dim:
            raise ValueError(f"eos pair teacher id {t} outside logits dim {logits_dim}")
        if t in shared and shared[t] != s:
            raise ValueError(f"eos pair {t}:{s} contradicts the content-shared special {t}:{shared[t]}")
    keep = {**shared, **eos_pairs}
    new = old.copy()
    drop = [t for t in added if t < logits_dim and t not in keep]
    new[drop] = -1
    for t, s in keep.items():
        new[t] = s
    vc = m.vocab_coverage()
    receiving = set(new[new >= 0].tolist())
    meta = dict(
        policy=("text-no-added-v1" if policy == "text-no-added-v1" else
                "shared-specials-v1" if not eos_pairs else "shared-specials-v1+eos-pair"),
        teacher_vocab_tokenizer=teacher_tok.get_vocab_size(with_added_tokens=True), logits_dim=int(logits_dim),
        teacher_added_tokens=len(added), teacher_added_excluded=len(drop),
        shared_special_kept={str(k): v for k, v in sorted(keep.items())},
        shared_special_names={str(k): added[k] for k in sorted(keep)},
        eos_pairs={str(k): v for k, v in sorted(eos_pairs.items())},
        mapped_rows=int((new >= 0).sum()), unmapped_rows=int((new < 0).sum()),
        unmapped_padded_rows=int(max(0, logits_dim - teacher_tok.get_vocab_size(with_added_tokens=True))),
        student_vocab=vc["student_vocab"], student_exact_in_teacher=vc["exact"], student_exact_frac=round(vc["exact_frac"], 6),
        student_expanded=vc["expanded"], student_dropped=vc["dropped"],
        distinct_student_ids_receiving_mass=len(receiving), student_ids_receiving_no_mass=vc["student_vocab"] - len(receiving),
        student_ids_receiving_no_mass_list=sorted(set(range(vc["student_vocab"])) - receiving)[:64],
        projection_sha256=hashlib.sha256(npy_bytes(new)).hexdigest())
    return new, meta


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--teacher-tokenizer", required=True)
    ap.add_argument("--student-tokenizer", required=True)
    ap.add_argument("--logits-dim", type=int, required=True, help="teacher output-head width (rows of the logits)")
    ap.add_argument("--eos-pair", action="append", default=[], metavar="TEACHER_ID:STUDENT_ID")
    ap.add_argument("--policy", choices=("shared-specials-v1", "text-no-added-v1"),
                    default="shared-specials-v1", help="explicit opt-in to exclude all teacher added tokens")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--expect-sha256", help="fail unless the built map has this file hash (method check against a frozen map)")
    a = ap.parse_args(argv)
    pairs = {int(x.split(":")[0]): int(x.split(":")[1]) for x in a.eos_pair}
    proj, meta = build_p1(a.student_tokenizer, a.teacher_tokenizer, a.logits_dim, pairs, policy=a.policy)
    if a.expect_sha256 and meta["projection_sha256"] != a.expect_sha256:
        print(f"map sha {meta['projection_sha256']} != expected {a.expect_sha256}", file=sys.stderr)
        return 2
    a.out.mkdir(parents=True, exist_ok=True)
    npy = a.out / f"{a.label}.P1_projection.npy"
    npy.write_bytes(npy_bytes(proj))
    assert sha256_file(npy) == meta["projection_sha256"]
    meta.update(label=a.label, teacher_tokenizer_sha256=sha256_file(a.teacher_tokenizer), student_tokenizer_sha256=sha256_file(a.student_tokenizer),
                teacher_tokenizer=str(a.teacher_tokenizer), student_tokenizer=str(a.student_tokenizer))
    (a.out / f"{a.label}.P1_meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in meta.items() if not k.endswith("_list")}, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
