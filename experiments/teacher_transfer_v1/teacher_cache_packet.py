#!/usr/bin/env python3
"""Teacher-parametric cache packet: re-encode the frozen KD replay windows in ANOTHER teacher's token ids (CPU only, no model).

Parametric version of the Private cache_writer_20261023 tools make_cache_plan.py + replay_window_preflight_ref.plan +
make_cache_spec.py. For every student window of the replay record (x.npy / y.npy / y_len.npy / left.npy, micro-batches [0, n)):
  - text blocks between student EOS (id 0, `<|endoftext|>`) are decoded to raw bytes and re-tokenised by the TEACHER tokenizer
    (canonical replay; byte round trip must hold, no teacher added token may appear: those rows stay CE-only);
  - the prompt is [teacher BOS] + teacher ids, a student EOS is TRANSLATED to the teacher EOS id (a logical byte unit 256);
  - logit_rows / student_positions bind each aligned labelled student position to the teacher prompt index whose logits predict it.
With the Qwen ids (bos = eos = <|endoftext|> 248044) this reproduces the existing chunk bodies byte for byte (tested).
Output packet (same layout t64_cache_hf.py and the CPU tool t64_cache_tool.py already read): PLAN.json, requests/chunk-NNN.json +
sentinel.json, valid.npy, canonical_logit_index.npy, SPEC_CANDIDATE_NOT_ADMITTED.json, SHA256SUMS. An existing PLAN.json is never
overwritten. Python because the contract is the HF `tokenizers` replay function and NumPy record arrays.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent))
from tt_common import token_bytes  # noqa: E402

PROTOCOL = "window-reset-v1_diagnostic-approved"
PAD_LABEL = 65535


def micro_sha(x_u16: np.ndarray) -> bytes:
    return hashlib.sha256(np.ascontiguousarray(x_u16, dtype=np.uint16).tobytes()).digest()[:8]


def plan_window(ids, student: Tokenizer, teacher: Tokenizer, bos_t: int, eos_t: int):
    """Returns (teacher prompt ids, teacher prompt index per student token or -1). Student EOS is translated, not rendered."""
    eos_s = student.token_to_id("<|endoftext|>")
    if eos_s is None:
        eos_s = student.token_to_id("<|t64_eos|>")
    if eos_s is None:
        raise ValueError("student EOS missing")
    specials = set(student.get_added_tokens_decoder())
    vocab = student.get_vocab_size(with_added_tokens=True)
    added_t = set(teacher.get_added_tokens_decoder())
    prompt = [bos_t]
    source_units, teacher_units, source_ends, target_ends, block = [], [], [], {}, []

    def flush():
        if not block:
            return
        raw = b"".join(block)
        text = raw.decode("utf8", errors="strict")
        tids = teacher.encode(text, add_special_tokens=False).ids
        if any(t in added_t for t in tids):
            raise ValueError("unexpected_teacher_control_in_text")
        pieces = [token_bytes(teacher.id_to_token(t)) for t in tids]
        if any(p is None or not p for p in pieces) or b"".join(pieces) != raw:
            raise ValueError("teacher_normalization_or_byte_roundtrip")
        for tid, piece in zip(tids, pieces):
            prompt.append(tid)
            teacher_units.extend(piece)
            target_ends[len(teacher_units)] = len(prompt) - 1
        block.clear()

    for value in ids:
        token = int(value)
        if token == eos_s:
            flush()
            prompt.append(eos_t)
            teacher_units.append(256)
            target_ends[len(teacher_units)] = len(prompt) - 1
            source_units.append(256)
        elif token in specials or not 0 <= token < vocab:
            raise ValueError("unsupported_student_special_or_id")
        else:
            piece = token_bytes(student.id_to_token(token))
            if piece is None or not piece:
                raise ValueError("non_byte_student_token")
            block.append(piece)
            source_units.extend(piece)
        source_ends.append(len(source_units))
    flush()
    if source_units != teacher_units:
        raise ValueError("logical_prefix_stream_mismatch")
    return prompt, [target_ends.get(end, -1) for end in source_ends]


def _body(samples) -> bytes:
    return (json.dumps(dict(protocol=PROTOCOL, samples=samples), separators=(",", ":")) + "\n").encode()


def build_plan(record: Path, student: Tokenizer, teacher: Tokenizer, bos_t: int, eos_t: int, out: Path, *, n_micro: int | None = None,
               chunk_micro: int = 40, shard_micro: int = 640, log=print) -> dict:
    started = time.monotonic()
    x = np.load(record / "x.npy", mmap_mode="r")
    y = np.load(record / "y.npy", mmap_mode="r")
    left = np.load(record / "left.npy", mmap_mode="r")
    lens = np.load(record / "y_len.npy")
    sha = np.load(record / "sha.npy")
    student_vocab = student.get_vocab_size(with_added_tokens=True)
    n_micro = n_micro or x.shape[0]
    assert x.ndim == 3 and x.shape == y.shape and x.shape[1] in (16, 32) and x.shape[2] == 256 and left.shape[:2] == x.shape[:2] and n_micro <= x.shape[0]
    bad = [i for i in range(n_micro) if not np.array_equal(sha[i], np.frombuffer(micro_sha(x[i]), dtype=np.uint8))]
    assert not bad, f"micro_sha mismatches {len(bad)}"
    index = np.full((n_micro,) + x.shape[1:], -1, dtype=np.int32)
    mask = np.zeros((n_micro,) + x.shape[1:], dtype=np.uint8)
    reasons, by_chunk, labelled, mismatches = Counter(), {}, 0, 0
    for micro in range(n_micro):
        bucket = by_chunk.setdefault(micro // chunk_micro, [])
        for row in range(x.shape[1]):
            yy = np.asarray(y[micro, row])
            lab = yy != PAD_LABEL
            labelled += int(lab.sum())
            n = int(np.flatnonzero(lab).max()) + 1 if lab.any() else 0
            assert n == int(lens[micro, row])
            if n == 0:
                reasons["no_labels"] += 1
                continue
            # Include one labelled continuation token in the native prompt.  The logits for
            # every selected row still come from its original causal prefix, while the next
            # teacher token (including the final row's gold) is now present and measurable.
            xx = np.asarray(x[micro, row, :n])
            if np.any(left[micro, row] > student_vocab):
                reasons["unknown_left_id"] += 1
                continue
            if np.any(yy[lab] >= student_vocab):
                raise ValueError("invalid_label_id")
            adjacent = np.ones(n, dtype=bool)
            adjacent[:-1] = (yy[:n - 1] == xx[1:]) | ~lab[:n - 1]
            mismatches += int((~adjacent & lab[:n]).sum())
            try:
                prompt, loc = plan_window(np.concatenate((xx, np.asarray([yy[n - 1]], dtype=xx.dtype))),
                                          student, teacher, bos_t, eos_t)
            except UnicodeDecodeError:
                reasons["partial_or_invalid_utf8_window"] += 1
                continue
            except ValueError as exc:
                reasons[str(exc)] += 1
                continue
            loc = np.asarray(loc[:n], dtype=np.int32)
            good = (loc >= 0) & lab[:n] & adjacent
            index[micro, row, :n] = loc
            mask[micro, row, :n] = good
            rows = loc[good].tolist()
            assert len(rows) == len(set(rows)) and all(0 <= i + 1 < len(prompt) for i in rows)
            if rows:
                student_positions = np.flatnonzero(good).tolist()
                gold = [int(prompt[i + 1]) for i in rows]
                gold_student = [int(yy[pos]) for pos in student_positions]
                bucket.append(dict(sample_id=f"{micro}:{row}", prompt_ids=prompt, logit_rows=rows,
                                   student_positions=student_positions, gold_teacher_ids=gold,
                                   gold_student_ids=gold_student))
            else:
                reasons["no_aligned_labelled_positions"] += 1
        if (micro + 1) % 500 == 0:
            log(f"micro {micro + 1}/{n_micro} {time.monotonic() - started:.0f}s")
    out = Path(out)
    (out / "requests").mkdir(parents=True, exist_ok=True)
    np.save(out / "canonical_logit_index.npy", index)
    np.save(out / "valid.npy", mask)
    chunks = []
    for c in sorted(by_chunk):
        samples = by_chunk[c]
        body = _body(samples)
        name = f"chunk-{c:03d}.json"
        (out / "requests" / name).write_bytes(body)
        lo, hi = c * chunk_micro, min(n_micro, (c + 1) * chunk_micro)
        rows_n = int(mask[lo:hi].sum())
        assert rows_n == sum(len(s["logit_rows"]) for s in samples)
        chunks.append(dict(chunk=c, shard=lo // shard_micro, micro_lo=lo, micro_hi=hi, request=name, request_bytes=len(body),
                           request_sha256=hashlib.sha256(body).hexdigest(), samples=len(samples), selected_rows=rows_n,
                           teacher_input_tokens=sum(len(s["prompt_ids"]) for s in samples),
                           max_prompt=max((len(s["prompt_ids"]) for s in samples), default=0)))
    s0 = [s for s in by_chunk.get(0, []) if s["sample_id"].startswith("0:")]
    sent = _body(s0)
    (out / "requests" / "sentinel.json").write_bytes(sent)
    plan = dict(schema="t64-cache-plan-v1", record=str(record), n_micro=n_micro, chunk_micro=chunk_micro, shard_micro=shard_micro,
                chunks=chunks, sentinel=dict(request="sentinel.json", request_sha256=hashlib.sha256(sent).hexdigest(), samples=len(s0),
                                             selected_rows=sum(len(s["logit_rows"]) for s in s0)),
                labelled_positions=labelled, aligned_labelled_positions=int(mask.sum()),
                labelled_coverage=float(mask.sum() / max(labelled, 1)), rejected_rows=dict(reasons),
                labelled_adjacency_mismatches=mismatches, max_prompt=max((c["max_prompt"] for c in chunks), default=0),
                max_samples=max((c["samples"] for c in chunks), default=0),
                max_selected_rows=max((c["selected_rows"] for c in chunks), default=0),
                teacher_input_tokens=sum(c["teacher_input_tokens"] for c in chunks), teacher_bos_id=bos_t, teacher_eos_id=eos_t,
                elapsed_s=time.monotonic() - started)
    (out / "PLAN.json").write_text(json.dumps(plan, indent=1) + "\n")
    return plan


def _ceil_to(v: float, q: int) -> int:
    return int(math.ceil(v / q) * q)


def build_spec(plan: dict, *, teacher: Tokenizer, projection_npy: Path, projection_meta: dict, model_id: str, out_dir: str,
               teacher_vocab: int, student_vocab: int) -> dict:
    """Host-pinned cache spec CANDIDATE (schema t64-projection-cache-v1); the host pins its own sha256 of the written file."""
    chunks = {plan["sentinel"]["request_sha256"]: dict(chunk_id="sentinel", micro_lo=0, micro_hi=1, verify_stride=1, kind="sentinel")}
    for c in plan["chunks"]:
        chunks[c["request_sha256"]] = dict(chunk_id=f"chunk-{c['chunk']:03d}", micro_lo=c["micro_lo"], micro_hi=c["micro_hi"],
                                           verify_stride=64, kind="chunk")
    assert len(chunks) == len(plan["chunks"]) + 1, "duplicate request hash"
    lim = dict(max_samples=_ceil_to(plan["max_samples"] * 1.02, 50), max_selected_rows=_ceil_to(plan["max_selected_rows"] * 1.01, 5000),
               max_prompt_tokens=_ceil_to(plan["max_prompt"] * 1.01, 10), max_wall_s=2400)
    keep = {int(k): v for k, v in projection_meta["shared_special_kept"].items()}
    added = sorted(int(i) for i in teacher.get_added_tokens_decoder())
    return dict(schema="t64-projection-cache-v1", model_id=model_id, projection_file=str(projection_npy),
                projection_policy=projection_meta["policy"], projection_sha256=projection_meta["projection_sha256"],
                shared_special_map={str(k): v for k, v in sorted(keep.items())},
                excluded_teacher_special_ids=[i for i in added if i not in keep], require_student_positions=True,
                student_vocab=int(student_vocab), teacher_vocab=int(teacher_vocab), teacher_bos_id=int(plan["teacher_bos_id"]),
                teacher_eos_id=int(plan["teacher_eos_id"]), request_sha256=sorted(chunks), limits=lim,
                cache=dict(top_k=64, out_dir=out_dir, min_free_bytes=40 * 1024 ** 3, chunks=chunks),
                host_note="CANDIDATE, not admitted. Cache chunks are written under a Private path and never returned.")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--record", type=Path, required=True, help="replay record dir (x.npy y.npy left.npy y_len.npy sha.npy)")
    ap.add_argument("--student-tokenizer", type=Path, required=True)
    ap.add_argument("--teacher-tokenizer", type=Path, required=True)
    ap.add_argument("--bos-id", type=int, required=True, help="teacher prompt start id (Nemotron <s> = 1; Qwen <|endoftext|> = 248044)")
    ap.add_argument("--eos-id", type=int, required=True, help="teacher id a student EOS is translated to (Nemotron </s> = 2)")
    ap.add_argument("--projection", type=Path, required=True)
    ap.add_argument("--projection-meta", type=Path, required=True)
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--chunk-out-dir", required=True, help="where the executor writes cache chunks (recorded in the spec)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-micro", type=int, default=0, help="only micro-batches [0, N) (default: the whole record)")
    a = ap.parse_args(argv)
    if (a.out / "PLAN.json").exists():
        sys.exit(f"{a.out}/PLAN.json exists; refusing to overwrite a packet")
    if a.n_micro == 1:
        sys.exit("--n-micro 1 makes the sentinel and chunk-000 the same request body; use 0 (all) or >= 2")
    student, teacher = Tokenizer.from_file(str(a.student_tokenizer)), Tokenizer.from_file(str(a.teacher_tokenizer))
    meta = json.loads(a.projection_meta.read_text())
    plan = build_plan(a.record, student, teacher, a.bos_id, a.eos_id, a.out, n_micro=a.n_micro or None)
    spec = build_spec(plan, teacher=teacher, projection_npy=a.projection, projection_meta=meta, model_id=a.model_id,
                      out_dir=a.chunk_out_dir, teacher_vocab=meta["logits_dim"],
                      student_vocab=student.get_vocab_size(with_added_tokens=True))
    assert plan["max_prompt"] <= spec["limits"]["max_prompt_tokens"] and plan["max_selected_rows"] <= spec["limits"]["max_selected_rows"]
    (a.out / "SPEC_CANDIDATE_NOT_ADMITTED.json").write_text(json.dumps(spec, indent=1, sort_keys=True) + "\n")
    files = sorted(p for p in a.out.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (a.out / "SHA256SUMS").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(a.out)}\n" for p in files))
    print(json.dumps({k: v for k, v in plan.items() if k != "chunks"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
