"""Expose saved T1 checkpoints to the unchanged AxiomicLabs ArithMark-3 runner."""
import argparse
from contextlib import nullcontext
import io
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import PreTrainedTokenizerFast

from experiments import t1_likelihood
from experiments.t1_arc_free import CHAT_ARC_PAIRING, CHAT_PLAN, checked, source


# https://huggingface.co/datasets/AxiomicLabs/Arithmark-3.0
REVISION = "6f6e59dd9b7e2c63455f7af7f838f9ecc3d0a746"
RUNNER = "09667e1ea05ecd8b91dbfea14a47365b555c72622afed9fc284c127ecd5e1bcd"
DATA = "bf8ab1a5193d52cdf0e05ff0b3ca226bdfcf416cb6e75562dcbe72e7e4559435"
ROOT = Path("/srv/wNVM/t64")
ARMS = {1310: None, 1330: "short", 1332: "short-kd", 1424: "matched-qa2"}


def main(engine):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=int, choices=ARMS, required=True)
    for name in ("tokenizer", "runner", "data"):
        parser.add_argument("--" + name, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--output", type=Path)
    args = parser.parse_args()

    official = source(args.runner, "arithmark3", RUNNER)
    # The official loader expects Path.open. Supply the verified stream in memory.
    data = io.BytesIO(checked(args.data, DATA))
    examples = official.load_arithmark_3(SimpleNamespace(open=lambda mode, encoding: io.TextIOWrapper(data, encoding=encoding)))
    arm = ARMS[args.job]
    matched = arm == "matched-qa2"
    config = SimpleNamespace(
        checkpoint=ROOT / "t1-mix-control-20261228/step-012288.pt",
        step=12288, branch="control", tokenizer=args.tokenizer, smoke=args.smoke,
        child=ROOT / f"t1-12288-{arm}-20261229/reply.pt" if arm else None,
        reply_arm=arm, reply_input=CHAT_PLAN if matched else None,
        reply_input_pin=CHAT_ARC_PAIRING if matched else None,
        batch_size=official.BATCH_SIZE,
    )
    lm, identity = t1_likelihood.load(config, engine)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=lm.tokenizer,
                                       pad_token=lm.tokenizer.id_to_token(0))
    if tokenizer.pad_token_id != 0 or len(tokenizer) != 16384:
        raise ValueError("Unexpected Pyra vocabulary or padding")
    # T1's grouped experts use BF16. The publisher already wraps CUDA in autocast.
    with torch.autocast("cpu", dtype=torch.bfloat16) if args.smoke else nullcontext():
        result = official.evaluate_arithmark_3(
            lm.model.model, tokenizer, "cpu" if args.smoke else "cuda", torch.bfloat16,
            examples[:2] if args.smoke else examples, official.BATCH_SIZE,
            official.MAX_CONTEXT, save_predictions=True,
        )
    if result["total"] != (2 if args.smoke else 1000):
        raise ValueError("Incomplete ArithMark-3 result")
    report = dict(job=args.job, identity=identity, revision=REVISION, runner=RUNNER, data=DATA,
                  batch_size=official.BATCH_SIZE, max_context=official.MAX_CONTEXT,
                  dtype="bfloat16", results=result)
    payload = json.dumps(report, allow_nan=False)
    if args.smoke:
        print(f"CPU preflight passed for {args.job}")
        return
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "result.json").open("x") as out:
        out.write(payload + "\n")


# tensor64-training-lead-2 · Codex GPT-6 · 01a2c2f8-269f-7f31-be0d-9bfe3b3ee649 · trial-dlq.12.53.3
