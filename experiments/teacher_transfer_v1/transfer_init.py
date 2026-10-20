#!/usr/bin/env python3
"""Skeleton: build the 8K embedding / LM-head slice from a teacher by row copy (+ FVT for the rest).

  exact rows     student string is a teacher vocab string -> teacher row copied BIT-IDENTICALLY (no cast, no scale)
  expanded rows  byte-level string absent from the teacher -> Fast Vocabulary Transfer (FVT): mean (fp32) of the
                 teacher rows of the teacher-BPE pieces of the same bytes, cast back to the teacher dtype
  special rows   special tokens absent from the teacher (e.g. <|pad|>) -> mean of the copied rows
Tied teachers (Qwen3.5) have one table; untied (Olmo-3) get a separate head slice built the same way.

This is the INIT only. It does not touch transformer layers (those keep teacher weights; the later ALM/self-distil
stage trains on top, plan Stage 3). Reads one tensor via safetensors safe_open; no model is instantiated.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from subset_exact_scorer import SubsetMap, build_map  # noqa: E402
from tt_common import load_tokenizer, sha256_file  # noqa: E402

SRC_EXACT, SRC_FVT, SRC_MEAN = 0, 1, 2


def build_slice(teacher_rows: torch.Tensor, m: SubsetMap) -> tuple[torch.Tensor, torch.Tensor]:
    """teacher_rows [V_t, d] -> (slice [V_s, d] same dtype, source code per row [V_s] uint8)."""
    d = teacher_rows.shape[1]
    out = torch.empty(m.vocab_size, d, dtype=teacher_rows.dtype)
    src = torch.full((m.vocab_size,), SRC_MEAN, dtype=torch.uint8)
    ex = [i for i, t in enumerate(m.exact) if t >= 0]
    out[ex] = teacher_rows[torch.tensor([m.exact[i] for i in ex])]
    src[ex] = SRC_EXACT
    for i, pieces in m.expansion.items():
        out[i] = teacher_rows[torch.tensor(pieces)].float().mean(0).to(teacher_rows.dtype)
        src[i] = SRC_FVT
    rest = [i for i in range(m.vocab_size) if int(src[i]) == SRC_MEAN]
    if rest:
        mean = out[ex].float().mean(0).to(teacher_rows.dtype)
        for i in rest:
            out[i] = mean
    return out, src


def load_teacher_tables(model_dir: str | Path) -> dict[str, torch.Tensor]:
    """Read only the embedding (and untied lm_head) tensors from the safetensors shards."""
    from safetensors import safe_open
    out: dict[str, torch.Tensor] = {}
    for f in sorted(Path(model_dir).glob("*.safetensors")):
        with safe_open(str(f), framework="pt") as sf:
            for k in sf.keys():
                if k.endswith("embed_tokens.weight") and ".visual." not in k and "embed" not in out:
                    out["embed"] = sf.get_tensor(k)
                elif k.endswith("lm_head.weight") and "head" not in out:
                    out["head"] = sf.get_tensor(k)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--student-tokenizer", default="experiments/t64_quality/tokenizer.json")
    ap.add_argument("--out", required=True, help="output .safetensors with embed (and head if untied)")
    a = ap.parse_args()
    from safetensors.torch import save_file
    tj = Path(a.model_dir) / "tokenizer.json"
    m = build_map(a.student_tokenizer, tj, load_tokenizer(tj))
    tabs = load_teacher_tables(a.model_dir)
    res, rep = {}, {"vocab_coverage": m.vocab_coverage(), "teacher_tokenizer_sha256": sha256_file(tj),
                    "student_tokenizer_sha256": sha256_file(a.student_tokenizer), "tied": "head" not in tabs}
    for name, t in tabs.items():
        sl, src = build_slice(t, m)
        res[name] = sl.contiguous()
        res[name + "_source"] = src
        ex = [i for i, x in enumerate(m.exact) if x >= 0]
        rep[name] = {"dtype": str(t.dtype), "teacher_shape": list(t.shape), "slice_shape": list(sl.shape),
                     "copied_bit_identical": bool(torch.equal(sl[ex], t[torch.tensor([m.exact[i] for i in ex])]))}
    save_file(res, a.out)
    rep["out_sha256"] = sha256_file(a.out)
    Path(a.out).with_suffix(".report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
