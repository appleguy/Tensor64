"""S1 reply training on paired evidence questions or screened short turns."""
import argparse
import json
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np

from experiments.evidence_practice import NAMES, TRAIN_CONTEXTS, digest, examples, panel_id
from n1data.matched import (COMPASS, COMPASS_TURNS, CONTEXT, ENGLISH_PANELS, EVIDENCE,
                            MEGATRON, PACKING, SHORT_TURNS, VOCABS, vocabulary)
from . import reply
from .identity import atomic_json, check_arm, sha256_file

BATCH = 8
STEPS = 64
KLM = VOCABS["klm4k"]


def mixed_examples():
    """Four independent name pairs per update, each with both questions."""
    rng = random.Random(181218)
    names = [s.split() for s in NAMES[:TRAIN_CONTEXTS]]
    subjects = [s for record in names for s in record[:2]]
    answers = [a for record in names for a in record[2:]]
    for _ in range(8):
        rng.shuffle(subjects)
        rng.shuffle(answers)
        groups = [" ".join(subjects[i:i+2] + answers[i:i+2]) for i in range(0, len(subjects), 2)]
        rows = list(examples(held=False, training_names=groups))
        pairs = [list(range(start, start + 16, 2)) for start in range(0, len(rows), 16)]
        for options in pairs:
            rng.shuffle(options)
        for _ in range(8):
            rng.shuffle(pairs)
            for options in pairs:
                i = options.pop()
                yield rows[i]
                yield rows[i + 1]


def encode_turns(tokenizer, rows, *, short, vocab=KLM):
    """Predict the first reply token from the last prompt token, then through EOS."""
    planes = np.zeros((len(rows), 5, CONTEXT), dtype=np.int16)
    planes[:, 2] = -1
    for example, (x, y, segment, position, mask) in zip(rows, planes, strict=True):
        prompt = example["prompt"]
        text = prompt + (example["reply"] if short else " " + example["answer"])
        prefix = tokenizer.encode(prompt, add_special_tokens=False).ids
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        n = len(ids)
        if (not prefix or ids[:len(prefix)] != prefix or n <= len(prefix) or n > CONTEXT
                or (short and n + 1 > 128) or (not short and n - len(prefix) != 3)
                or tokenizer.decode(ids, skip_special_tokens=False) != text
                or any(t in (vocab.bos, vocab.eos, vocab.pad) or not 0 <= t < vocab.size for t in ids)):
            raise ValueError("Invalid turn length, boundary or token")
        x[:n] = ids
        y[:n] = ids[1:] + [vocab.eos]
        segment[:n] = 0
        position[:n] = np.arange(n)
        mask[len(prefix) - 1:n] = 1
    facts = dict(train_sha=digest(planes.tobytes()), rows=len(rows),
                 reply_targets=int(planes[:, 4].sum()), eos_targets=len(rows),
                 prompt_targets=int(((planes[:, 2] == 0) & (planes[:, 4] == 0)).sum()))
    return planes, facts


def short_rows(tokenizer, payload, expected, *, vocab=KLM):
    """One pass over the pinned in-memory JSONL stream, without padding examples."""
    if not payload or digest(payload) != expected:
        raise ValueError("Wrong short turn stream")
    rows = [json.loads(line) for line in payload.splitlines()]
    if not rows or len(rows) % BATCH or len({r["prompt"] for r in rows}) != len(rows):
        raise ValueError("Expected full batches of distinct short turns")
    for row in rows:
        if (set(row) != {"prompt", "reply"} or not row["prompt"].startswith("Question: ")
                or not row["prompt"].endswith("\nAnswer:") or row["prompt"].count("\n") != 1
                or not row["reply"].startswith(" ") or not row["reply"].strip()
                or len(row["reply"].splitlines()) != 1 or row["reply"] != row["reply"].rstrip()):
            raise ValueError("Expected a single question and short answer")
    planes, facts = encode_turns(tokenizer, rows, short=True, vocab=vocab)
    facts.update(turns_sha256=expected, panel_sha256=panel_id(ENGLISH_PANELS),
                 max_positions=int((planes[:, 2] == 0).sum(1).max()) + 1)
    return planes, facts


def practice_rows(tokenizer, mode="paired"):
    """One question per row. Score the three label pieces and the single final EOS."""
    if mode not in ("paired", "mixed", "rank"):
        raise ValueError("Unknown practice mode")
    rows = list(examples(held=False) if mode == "paired" else mixed_examples())
    if len(rows) != STEPS * BATCH * (1 if mode == "paired" else 8):
        raise ValueError("Incomplete evidence practice pass")
    planes, facts = encode_turns(tokenizer, rows, short=False)
    facts.update(practice_sha256=panel_id(rows), panel_sha256=panel_id(list(examples(held=True))))
    if mode != "paired":
        facts["practice_mode"] = mode
    if mode == "rank":
        # Adjacent questions present the same two lines, but require opposite
        # keys. Compare only at the first difference, before the answer itself
        # can leak which label to choose. Neither prompt length need match.
        keys = planes[:, 1][planes[:, 4] == 1].reshape(len(rows), 4)[:, :3]
        other = keys[np.arange(len(rows)) ^ 1]
        different = keys != other
        if not different.any(1).all() or (other <= 0).any():
            raise ValueError("Expected distinct, non-padding paired keys")
        first = different.argmax(1)
        start = planes[:, 4].argmax(1)
        labels = np.zeros_like(planes[:, 1])
        row = np.arange(len(rows))
        labels[row, start + first] = other[row, first]
        facts["foil_sha256"] = digest(labels.tobytes())
        planes = np.concatenate((planes, labels[:, None, :]), axis=1)
    return planes, facts


def prepare(root, parent_root, parent_export_sha256, parent_mlflow_run_id, raw_tokenizer, mode="paired",
            *, turns=None, turns_sha256=None, compass_step=None):
    from tokenizers import Tokenizer
    parent = check_arm(parent_root / "arm")
    cfg = parent["resolved"]
    native = compass_step is not None
    if native and (compass_step not in (8192, 32768) or mode != "short"):
        raise ValueError("Compass short turns require the 8192 or 32768 parent")
    step = compass_step if native else 8192
    key, vocab = ("compass", COMPASS) if native else ("klm4k", KLM)
    stage = parent_root / f"run/train{step}"
    export = stage / "export/model.pt"
    receipt = json.loads((stage / "receipt.json").read_bytes())
    if (cfg["data"]["packing"] != (MEGATRON if native else PACKING)
            or vocabulary(cfg, compass=native) != vocab or (not native and cfg["variant"] != "ce")
            or cfg["data"]["context"] != CONTEXT or cfg["env"].get("T64_S1_REFINEMENT")
            or receipt["step"] != step or receipt["run_id"] != parent["run_id"]
            or receipt["binding_sha"] != parent["binding_sha"]
            or receipt["export_sha256"] != parent_export_sha256 or sha256_file(export) != parent_export_sha256):
        raise ValueError(f"Expected the selected {key} {step} export")
    if digest(raw_tokenizer) != vocab.sha256:
        raise ValueError(f"Wrong {key} tokenizer")
    tokenizer = Tokenizer.from_str(raw_tokenizer.decode())
    if mode == "short":
        planes, facts = short_rows(tokenizer, turns, turns_sha256, vocab=vocab)
        if native:
            packing, variant, comparison = COMPASS_TURNS, "compass-turns", "s1.maturity"
        else:
            facts.update(eval_manifest_sha256=cfg["data_sha"], eval_path=cfg["data"]["path"])
            packing, variant, comparison = SHORT_TURNS, "short-turns", "s1.english"
    else:
        planes, facts = practice_rows(tokenizer, mode)
        packing, variant = EVIDENCE, "evidence"
        comparison = "s1.evidence" if mode == "paired" else "s1.selection"
    # The shared reply publisher reads a small input manifest. The actual rows stay in RAM.
    manifest = root / "practice/overlay.json"
    meta = dict(format=packing, tokenizer=key, tokenizer_sha256=vocab.sha256, **facts)
    if not manifest.exists():
        atomic_json(manifest, meta)
    elif json.loads(manifest.read_bytes()) != meta:
        raise ValueError("Practice input changed")
    facts["manifest_sha"] = sha256_file(manifest)
    study = SimpleNamespace(parent=parent_root, export=export, parent_export_sha256=parent_export_sha256,
                            parent_mlflow_run_id=parent_mlflow_run_id, updates=len(planes) // BATCH, prompt_weight=0,
                            pack=str(manifest.parent))
    env = dict(cfg["env"], T64_GLOBAL_ROWS=str(BATCH), T64_MICRO_ROWS=str(BATCH))
    data = dict(packing=packing, global_rows=BATCH, micro_rows=BATCH, context=CONTEXT,
                tokenizer=key, tokenizer_sha256=vocab.sha256)
    return reply.bind(root, parent, receipt, study, planes, facts, env=env, variant=variant,
                      role="control" if mode == "mixed" else "treatment", comparison=comparison, data=data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "parent", "l1"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--parent-export-sha256", required=True)
    parser.add_argument("--parent-mlflow-run-id", required=True)
    parser.add_argument("--compass-step", type=int, choices=(8192, 32768),
                        help="Take native S1 weights at this step for a short-turn pass")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--mode", choices=("paired", "mixed", "rank", "short"), default="paired")
    parser.add_argument("--turns", type=Path, help="JSONL file or pipe for short turns")
    parser.add_argument("--turns-sha256")
    args = parser.parse_args()
    if (args.mode == "short") != bool(args.turns) or bool(args.turns) != bool(args.turns_sha256):
        parser.error("Use --turns and --turns-sha256 together in short mode only")
    label = "s1.evidence.paired" if args.mode == "paired" else f"s1.selection.{args.mode}"
    if args.mode == "short":
        label = "s1.english.short"
    if args.compass_step:
        label = f"s1.maturity.from-{args.compass_step}"
    os.environ.setdefault("T64_MLFLOW_RUN_LABEL", label)
    root = args.root.resolve()
    chat, steps = prepare(root, args.parent.resolve(), args.parent_export_sha256,
                          args.parent_mlflow_run_id, sys.stdin.buffer.read(), args.mode,
                          turns=args.turns.read_bytes() if args.turns else None, turns_sha256=args.turns_sha256,
                          compass_step=args.compass_step)
    result = reply.run_prepared(chat, steps, root, args.l1, prepare_only=args.prepare_only)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
