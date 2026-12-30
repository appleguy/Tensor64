"""Stock PC likelihood panels for T1 mix endpoints and the paired reply children."""
import argparse
from importlib.metadata import version
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from tokenizers import Tokenizer

from experiments import native_lm_eval as native
from experiments.t1_arc_free import (
    CHAT_ARC_PAIRING, CHAT_ARMS, ENGINE, NATIVE, PYRA, REPLY_PLANS,
    MIX_PARENTS, WINDOW512_FITS, check_mix_parent, check_reply_input, checked, load_child, paired_endpoint, source,
)

PANELS = {"arc_easy": 2376, "arc_challenge": 1172, "hellaswag": 10042, "piqa": 1838}
TRAIN_SPANS = {"span128": 128, "span2048": 2048}
TAPER_BRANCH = "taper2048"
TAPER_PIN = ("54215f92bd387daba198502e7d86028caa246485",
             "a0d79963508ac42bf53905c33bdddb23bc6bb2f2c60fb66d99970ee6abe5efc5")
PRIMARY_PIN = ("2eda2285b88fc873617e5ea18f75089292bb3fd0",
               "8c3866dc1a6164133986e6b8c161adf45fa443e2ef2672355c27c54d9af08671")
# These two checkpoints match T2 XL at 16,384 and 32,768 updates by target count.
PRIMARY_STEPS = (2048, 4096)
ARMS = {
    **dict.fromkeys(PRIMARY_STEPS, ("primary",)),
    12288: ("control", "wiki8"),
    12800: tuple(TRAIN_SPANS),
    13824: (*TRAIN_SPANS, TAPER_BRANCH),
    15872: ("span2048",),
}
ARC_TASKS = ("arc_easy", "arc_challenge")
QA2_ARMS = ("short", "short-kd", "uniform", "uniform-kd")
CHAT_PARENT = MIX_PARENTS[12288][:2]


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


def child_path(args):
    child = getattr(args, "child", None)
    arm, plan, pair_pin, clean_pin, quarter_pin = (
        getattr(args, key, None) for key in
        ("reply_arm", "reply_input", "reply_input_pin", "clean_stream_pin", "quarter_stream_pin")
    )
    if child is None:
        if any(value is not None for value in (arm, plan, pair_pin, clean_pin, quarter_pin)):
            raise ValueError("Reply binding requires --child")
        return None
    if args.step in PRIMARY_STEPS:
        raise ValueError("The primary comparison uses the unadapted checkpoint")
    if getattr(args, "branch", None) == "wiki8":
        raise ValueError("Wiki8 is a base checkpoint without a bound reply child")
    if getattr(args, "branch", None) == TAPER_BRANCH:
        raise ValueError("The taper2048 stock endpoint requires the base checkpoint")
    if arm in QA2_ARMS:
        if args.step != 12288 or any(v is not None for v in (plan, pair_pin, clean_pin, quarter_pin)):
            raise ValueError("QA2 scoring requires the 12288 parent without chat inputs")
        return child
    if not paired_endpoint(args.step, arm, pair_pin) or (arm in CHAT_ARMS and pair_pin != CHAT_ARC_PAIRING):
        if arm in WINDOW512_FITS:
            raise ValueError("Use step 15872 or the step 12288 control for the chat1m QA2 comparison")
        raise ValueError("Use the verified 12288 parent or 13824/15872 matched QA2 with the exact reply input pin")
    check_reply_input(arm, plan, pair_pin, clean_pin, quarter_pin=quarter_pin, scoring=True)
    return child


def endpoint(step, branch=None):
    """Retain the original 12288 control default. Wiki8 is explicitly selected."""
    arms = ARMS[step]
    if branch is None and (step == 12288 or len(arms) == 1):
        branch = arms[0]
    if branch not in arms:
        raise ValueError(f"Step {step} requires --branch from {arms}")
    if branch == "primary":
        # This checkpoint predates the mix branches. Its recipe has no branch field.
        return dict(study="t1.pretraining.compass", source_mix="compass",
                    rows=dict(fineweb=58, dclm=48, cosmopedia=14, finephrase=8))
    if branch == TAPER_BRANCH:
        return dict(study="t1.mix.taper2048", branch=TAPER_BRANCH, parent_branch="span2048",
                    source_mix="compass", train_span=2048, schedule="linear",
                    schedule_start=13312, schedule_end=13824, final_lr=8e-5)
    identity = dict(study=f"t1.mix.{branch}", branch=branch,
                    parent_branch="steady" if step == 12288 else "control",
                    source_mix="wiki8" if branch == "wiki8" else "compass")
    if branch in TRAIN_SPANS:
        identity["train_span"] = TRAIN_SPANS[branch]
    return identity


def load(args, engine=None):
    child = child_path(args)
    arm = endpoint(args.step, getattr(args, "branch", None))
    if engine is None:
        checked(Path(native.__file__), NATIVE)
        engine = source(args.engine, "v6_throughput", ENGINE)
    tok = Tokenizer.from_str(checked(args.tokenizer, PYRA).decode())
    if tok.get_vocab_size() != 16384 or tok.token_to_id("<|endoftext|>") != 1:
        raise ValueError("Expected Pyra 16K with EOS 1")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    recipe = state["recipe"]
    expected = dict(name="T1", origin="random", engine=ENGINE, tokenizer=PYRA, vocab_size=16384,
                    length=2048, pad=0, eos=1, bos=None, router="layer",
                    **arm)
    if state["step"] != args.step or any(k not in recipe or recipe[k] != v for k, v in expected.items()):
        raise ValueError("Unexpected T1 mix endpoint")
    if args.step in PRIMARY_STEPS and (
            "branch" in recipe or (state["revision"], state["source_sha256"]) != PRIMARY_PIN):
        raise ValueError("Unexpected primary checkpoint lineage")
    if arm.get("branch") == TAPER_BRANCH and (state["revision"], state["source_sha256"]) != TAPER_PIN:
        raise ValueError("Unexpected taper2048 checkpoint lineage")
    if child is not None:
        check_mix_parent(state, args.step)
    device = "cpu" if args.smoke else "cuda"
    model = engine.build(False, device, vocab_size=16384, bos_token_id=None)
    model.config.pad_token_id = 0
    model.load_state_dict(state["model"], strict=True)
    if model.lm_head.weight is not model.model.embed_tokens.weight:
        raise ValueError("Expected tied T1 output")
    identity = dict(expected, step=args.step, revision=state["revision"], source=state["source_sha256"],
                    checkpoint=str(args.checkpoint), native=NATIVE, batch_size=args.batch_size)
    if args.step in PRIMARY_STEPS:
        identity["branch"] = "primary"
    if child is not None:
        report = {}
        # The shared loader validates the raw model. NativeLM wraps it for likelihood.
        adaptation = load_child(args, state, SimpleNamespace(model=model), report, child)
        identity = dict(parent=identity,
                        child=dict(checkpoint=report["child"], updates=report["step"], adaptation=adaptation))
    lm = T1LM(model, tok, context=recipe["length"], device=device, batch_size=args.batch_size)
    return lm, identity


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


def panel_samples(result, task):
    rows = result["samples"][task]
    if len(rows) != PANELS[task] or any(row["doc_id"] != i for i, row in enumerate(rows)):
        raise ValueError(f"Expected full ordered {task} panel")
    return rows


def paired_flips(reference, candidate, task):
    """Return correctness flips for matching full stock result panels."""
    fields = ("doc_hash", "prompt_hash", "target_hash", "arguments", "filter")
    metrics = ("acc", "acc_norm")
    flips = {metric: {"gained": [], "lost": []} for metric in metrics}
    for a, b in zip(panel_samples(reference, task), panel_samples(candidate, task), strict=True):
        doc_id = a["doc_id"]
        if any(a[field] != b[field] for field in fields):
            raise ValueError(f"Expected matching {task} sample at doc_id {doc_id}")
        for metric in metrics:
            before, after = a[metric], b[metric]
            if before not in (0, 1) or after not in (0, 1):
                raise ValueError(f"Expected binary {task} {metric} at doc_id {doc_id}")
            if before != after:
                flips[metric]["gained" if after else "lost"].append(doc_id)
    return flips


def main(engine=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if engine is None:
        parser.add_argument("--engine", type=Path, required=True)
    for key in ("tokenizer", "checkpoint"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--step", type=int, required=True, choices=ARMS)
    parser.add_argument("--branch", choices=("primary", "control", "wiki8", *TRAIN_SPANS, TAPER_BRANCH),
                        help="Required at steps 12800 and 13824. The evaluation context is 2048 tokens.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--tasks", nargs="+", choices=PANELS)
    parser.add_argument("--child", type=Path, help="Adapted reply.pt. --checkpoint remains the parent")
    parser.add_argument("--reply-arm", choices=(*REPLY_PLANS, *QA2_ARMS))
    parser.add_argument("--reply-input", choices=dict.fromkeys(REPLY_PLANS.values()))
    parser.add_argument("--reply-input-pin")
    parser.add_argument("--clean-stream-pin")
    parser.add_argument("--quarter-stream-pin")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--smoke", action="store_true")
    group.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.tasks is None:
        args.tasks = list(ARC_TASKS if args.child else PANELS)
    try:
        child_path(args)
        endpoint(args.step, args.branch)
    except ValueError as exc:
        parser.error(str(exc))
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
        panel_samples(result, task)
        for key in ("acc,none", "acc_norm,none"):
            if not math.isfinite(result["results"][task][key]):
                raise ValueError(f"Invalid {task} {key}")
    result["t1"] = dict(identity, precision="CUDA BF16 autocast, FP32 log probabilities",
                        lm_eval=version("lm_eval"), **lm.counts)
    with args.output.open("x") as out:
        json.dump(result, out, default=handle_non_serializable, allow_nan=False)


if __name__ == "__main__":
    main()
