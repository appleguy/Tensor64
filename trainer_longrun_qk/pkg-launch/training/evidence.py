"""KLM reply training on paired evidence questions."""
import argparse
import json
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np

from experiments.evidence_practice import NAMES, TRAIN_CONTEXTS, digest, examples, panel_id
from n1data.matched import CONTEXT, EVIDENCE, PACKING, VOCABS, vocabulary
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


def practice_rows(tokenizer, mode="paired"):
    """One question per row. Score the three label pieces and the single final EOS."""
    if mode not in ("paired", "mixed", "rank"):
        raise ValueError("Unknown practice mode")
    rows = list(examples(held=False) if mode == "paired" else mixed_examples())
    if len(rows) != STEPS * BATCH * (1 if mode == "paired" else 8):
        raise ValueError("Incomplete evidence practice pass")
    planes = np.zeros((len(rows), 5, CONTEXT), dtype=np.int16)
    planes[:, 2] = -1
    for example, (x, y, segment, position, mask) in zip(rows, planes, strict=True):
        prompt = example["prompt"]
        text = prompt + " " + example["answer"]
        prefix = tokenizer.encode(prompt, add_special_tokens=False).ids
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        n = len(ids)
        if (not prefix or ids[:len(prefix)] != prefix or n - len(prefix) != 3 or n > CONTEXT
                or tokenizer.decode(ids, skip_special_tokens=False) != text
                or any(t in (KLM.bos, KLM.eos, KLM.pad) or t >= KLM.size for t in ids)):
            raise ValueError("Expected an unchanged KLM prompt and a three-piece label")
        x[:n] = ids
        y[:n] = ids[1:] + [KLM.eos]
        segment[:n] = 0
        position[:n] = np.arange(n)
        mask[len(prefix) - 1:n] = 1
    facts = dict(train_sha=digest(planes.tobytes()), practice_sha256=panel_id(rows),
                 panel_sha256=panel_id(list(examples(held=True))), rows=len(rows),
                 reply_targets=int(planes[:, 4].sum()), eos_targets=len(rows),
                 prompt_targets=int(((planes[:, 2] == 0) & (planes[:, 4] == 0)).sum()))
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


def prepare(root, parent_root, parent_export_sha256, parent_mlflow_run_id, raw_tokenizer, mode="paired"):
    from tokenizers import Tokenizer
    parent = check_arm(parent_root / "arm")
    cfg = parent["resolved"]
    stage = parent_root / "run/train8192"
    export = stage / "export/model.pt"
    receipt = json.loads((stage / "receipt.json").read_bytes())
    if (cfg["data"]["packing"] != PACKING or vocabulary(cfg) != KLM or cfg["variant"] != "ce"
            or cfg["data"]["context"] != CONTEXT or cfg["env"].get("T64_S1_REFINEMENT")
            or receipt["step"] != 8192 or receipt["run_id"] != parent["run_id"]
            or receipt["binding_sha"] != parent["binding_sha"]
            or receipt["export_sha256"] != parent_export_sha256 or sha256_file(export) != parent_export_sha256):
        raise ValueError("Expected the selected KLM 8192 CE export")
    if digest(raw_tokenizer) != KLM.sha256:
        raise ValueError("Wrong KLM tokenizer")
    planes, facts = practice_rows(Tokenizer.from_str(raw_tokenizer.decode()), mode)
    # The shared reply publisher reads a small input manifest. The actual rows stay in RAM.
    manifest = root / "practice/overlay.json"
    meta = dict(format=EVIDENCE, tokenizer="klm4k", tokenizer_sha256=KLM.sha256, **facts)
    if not manifest.exists():
        atomic_json(manifest, meta)
    elif json.loads(manifest.read_bytes()) != meta:
        raise ValueError("Practice input changed")
    facts["manifest_sha"] = sha256_file(manifest)
    study = SimpleNamespace(parent=parent_root, export=export, parent_export_sha256=parent_export_sha256,
                            parent_mlflow_run_id=parent_mlflow_run_id, updates=len(planes) // BATCH, prompt_weight=0,
                            pack=str(manifest.parent))
    env = dict(cfg["env"], T64_GLOBAL_ROWS=str(BATCH), T64_MICRO_ROWS=str(BATCH))
    data = dict(packing=EVIDENCE, global_rows=BATCH, micro_rows=BATCH, context=CONTEXT,
                tokenizer="klm4k", tokenizer_sha256=KLM.sha256)
    return reply.bind(root, parent, receipt, study, planes, facts, env=env, variant="evidence",
                      role="control" if mode == "mixed" else "treatment",
                      comparison="s1.evidence" if mode == "paired" else "s1.selection", data=data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "parent", "l1"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--parent-export-sha256", required=True)
    parser.add_argument("--parent-mlflow-run-id", required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--mode", choices=("paired", "mixed", "rank"), default="paired")
    args = parser.parse_args()
    label = "s1.evidence.paired" if args.mode == "paired" else f"s1.selection.{args.mode}"
    os.environ.setdefault("T64_MLFLOW_RUN_LABEL", label)
    root = args.root.resolve()
    chat, steps = prepare(root, args.parent.resolve(), args.parent_export_sha256,
                          args.parent_mlflow_run_id, sys.stdin.buffer.read(), args.mode)
    result = reply.run_prepared(chat, steps, root, args.l1, prepare_only=args.prepare_only)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
