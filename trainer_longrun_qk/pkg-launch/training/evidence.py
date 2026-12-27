"""One 64-update KLM finish on the invented paired evidence questions."""
import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from experiments.evidence_practice import digest, examples, panel_id
from n1data.matched import CONTEXT, EVIDENCE, PACKING, VOCABS, vocabulary
from . import reply
from .identity import atomic_json, check_arm, sha256_file

BATCH = 8
STEPS = 64
KLM = VOCABS["klm4k"]


def practice_rows(tokenizer):
    """One question per row. Score the three label pieces and the single final EOS."""
    rows = list(examples(held=False))
    if len(rows) != STEPS * BATCH:
        raise ValueError("Expected one pass of 512 independent questions")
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
    return planes, facts


def prepare(root, parent_root, parent_export_sha256, parent_mlflow_run_id, raw_tokenizer):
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
    planes, facts = practice_rows(Tokenizer.from_str(raw_tokenizer.decode()))
    # The shared reply publisher reads a small input manifest. The actual rows stay in RAM.
    manifest = root / "practice/overlay.json"
    meta = dict(format=EVIDENCE, tokenizer="klm4k", tokenizer_sha256=KLM.sha256, **facts)
    if not manifest.exists():
        atomic_json(manifest, meta)
    elif json.loads(manifest.read_bytes()) != meta:
        raise ValueError("Practice input changed")
    facts["manifest_sha"] = sha256_file(manifest)
    study = SimpleNamespace(parent=parent_root, export=export, parent_export_sha256=parent_export_sha256,
                            parent_mlflow_run_id=parent_mlflow_run_id, updates=STEPS, prompt_weight=0,
                            pack=str(manifest.parent))
    env = dict(cfg["env"], T64_GLOBAL_ROWS=str(BATCH), T64_MICRO_ROWS=str(BATCH))
    data = dict(packing=EVIDENCE, global_rows=BATCH, micro_rows=BATCH, context=CONTEXT,
                tokenizer="klm4k", tokenizer_sha256=KLM.sha256)
    return reply.bind(root, parent, receipt, study, planes, facts, env=env, variant="evidence",
                      role="treatment", comparison="s1.evidence", data=data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "parent", "l1"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--parent-export-sha256", required=True)
    parser.add_argument("--parent-mlflow-run-id", required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("T64_MLFLOW_RUN_LABEL", "s1.evidence.paired")
    root = args.root.resolve()
    chat, steps = prepare(root, args.parent.resolve(), args.parent_export_sha256,
                          args.parent_mlflow_run_id, sys.stdin.buffer.read())
    result = reply.run_prepared(chat, steps, root, args.l1, prepare_only=args.prepare_only)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
