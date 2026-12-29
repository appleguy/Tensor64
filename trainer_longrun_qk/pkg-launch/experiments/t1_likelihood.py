"""Stock PC likelihood panels for the T1 mix control and continued full-span arm."""
import argparse
from importlib.metadata import version
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from tokenizers import Tokenizer

from experiments import native_lm_eval as native
from experiments.t1_arc_free import ENGINE, PYRA, NATIVE, checked, source

PANELS = {"arc_easy": 2376, "arc_challenge": 1172, "hellaswag": 10042, "piqa": 1838}
ARMS = {12288: ("control", "steady"), 15872: ("span2048", "control")}


class CausalForward(torch.nn.Module):
    """NativeLM right-pads. Only live causal positions contribute to the score."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, ids, segment, pos):
        return (self.model(ids, use_cache=False).logits,)


class T1LM(native.NativeLM):
    def __init__(self, model, tokenizer, *, device, batch_size, context):
        super().__init__(CausalForward(model), tokenizer, device=device, batch_size=batch_size,
                         context=context, tokenizer_id="tensor64-" + PYRA,
                         vocab=SimpleNamespace(size=16384, pad=0, eos=1, bos=None))
        self.counts = dict(choices=0, clipped=0, removed_tokens=0, overflow=0)

    def _loglikelihood_tokens(self, requests, **kwargs):
        for _, prefix, target in requests:
            self.counts["choices"] += 1
            if len(target) > self.max_length:
                self.counts["overflow"] += 1
                raise ValueError(f"Continuation exceeds native context: {self.counts}")
            removed = max(0, max(1, len(prefix)) + len(target) - 1 - self.max_length)
            self.counts["clipped"] += int(removed > 0)
            self.counts["removed_tokens"] += removed
        return super()._loglikelihood_tokens(requests, **kwargs)


def load(args, engine=None):
    if engine is None:
        checked(Path(native.__file__), NATIVE)
        engine = source(args.engine, "v6_throughput", ENGINE)
    tok = Tokenizer.from_str(checked(args.tokenizer, PYRA).decode())
    if tok.get_vocab_size() != 16384 or tok.token_to_id("<|endoftext|>") != 1:
        raise ValueError("Expected Pyra 16K with EOS 1")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    recipe = state["recipe"]
    arm, parent = ARMS[args.step]
    expected = dict(name="T1", origin="random", engine=ENGINE, tokenizer=PYRA, vocab_size=16384,
                    length=2048, pad=0, eos=1, bos=None, router="layer", source_mix="compass",
                    study="t1.mix." + arm, branch=arm, parent_branch=parent)
    if args.step == 15872:
        expected["train_span"] = 2048
    if state["step"] != args.step or any(recipe[k] != v for k, v in expected.items()):
        raise ValueError("Unexpected T1 mix endpoint")
    device = "cpu" if args.smoke else "cuda"
    model = engine.build(False, device, vocab_size=16384, bos_token_id=None)
    model.config.pad_token_id = 0
    model.load_state_dict(state["model"], strict=True)
    if model.lm_head.weight is not model.model.embed_tokens.weight:
        raise ValueError("Expected tied T1 output")
    lm = T1LM(model, tok, context=recipe["length"], device=device, batch_size=args.batch_size)
    return lm, dict(expected, step=args.step, revision=state["revision"], source=state["source_sha256"],
                    checkpoint=str(args.checkpoint), native=NATIVE, batch_size=args.batch_size)


def smoke(lm):
    from lm_eval.api.instance import Instance
    pairs = [("", "A"), ("The sky is", " blue")]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        scores = lm.loglikelihood([Instance("loglikelihood", {}, pair, i) for i, pair in enumerate(pairs)])
    if lm.prefix_token_id != 1 or len(scores) != 2 or not all(math.isfinite(s) and s < 0 for s, _ in scores):
        raise ValueError("Invalid T1 smoke likelihood")
    try:
        lm._loglikelihood_tokens([(None, [1], [8] * (lm.max_length + 1))])
    except ValueError as exc:
        if lm.counts["overflow"] == 1 and "Continuation exceeds" in str(exc):
            return
        raise
    raise AssertionError("Overlong continuation accepted")


def main(engine=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if engine is None:
        parser.add_argument("--engine", type=Path, required=True)
    for key in ("tokenizer", "checkpoint"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--step", type=int, required=True, choices=ARMS)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--tasks", nargs="+", choices=PANELS, default=list(PANELS))
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--smoke", action="store_true")
    group.add_argument("--output", type=Path)
    args = parser.parse_args()
    if version("lm_eval") != "0.4.12":
        parser.error("Expected lm_eval==0.4.12")
    lm, identity = load(args, engine)
    if args.smoke:
        smoke(lm)
        print(json.dumps(dict(identity, cpu_smoke="passed")))
        return
    from lm_eval import simple_evaluate
    from lm_eval.utils import handle_non_serializable
    result = simple_evaluate(model=lm, tasks=args.tasks, num_fewshot=0, log_samples=True)
    for task in args.tasks:
        rows = result["samples"][task]
        if len(rows) != PANELS[task] or any(r["doc_id"] != i for i, r in enumerate(rows)):
            raise ValueError(f"Expected full ordered {task} panel")
        for key in ("acc,none", "acc_norm,none"):
            if not math.isfinite(result["results"][task][key]):
                raise ValueError(f"Invalid {task} {key}")
    result["t1"] = dict(identity, precision="CUDA BF16 autocast, FP32 log probabilities",
                        lm_eval=version("lm_eval"), **lm.counts)
    with args.output.open("x") as out:
        json.dump(result, out, default=handle_non_serializable, allow_nan=False)


if __name__ == "__main__":
    main()
