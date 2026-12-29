"""Compare a matched lean Flux pair through the frozen 1136 Broad64 scorer."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import time
from types import ModuleType

import torch
from tokenizers import Tokenizer


SCORER = "45db95f01216bb59a09a121cf6a00d911976972f70d235639b5d95afbbf2a093"
REFERENCE = "c1207bff51354cdc78e698527ad0fc6d51249f95d0c791815f9fd47c57e71093"
HELD = "2e8cfaf7ea49edbed53fbd189ee7651999b1cbf70807834bca1867f04332f3d2"
STEP = 4096


def scorer_module(path):
    raw = path.read_bytes()
    digest = subprocess.check_output(["zhash", "-"], input=raw).decode().split()[0]
    if digest != SCORER:
        raise ValueError("Expected the frozen 1136 Haidass evaluator")
    scorer = ModuleType("haidass_broad64")
    exec(compile(raw, str(path), "exec"), scorer.__dict__)
    return scorer


def paired_identity(scorer, baseline, candidate, configs):
    identities = [state["identity"] for state in (baseline, candidate)]
    for state, cfg, identity in zip((baseline, candidate), configs, identities, strict=True):
        if state["step"] != STEP:
            raise ValueError(f"Expected lean step {STEP}, found {state['step']}")
        if (identity["config"] != asdict(cfg) or identity["seed"] != 181218
                or identity["pkm"] is not False or identity["phrases"] is not False
                or identity["model_sha"] != scorer.MODEL or identity["pilot_sha"] != scorer.PILOT
                or identity["stream_revision"] != scorer.SOURCE or identity["held"] != HELD
                or not identity["cursor_after_4096"]
                or len(identity["train"]) != 32 or len(set(identity["train"])) != 32):
            raise ValueError("Expected the matched lean Flux training identity")
    left, right = identities
    if (right["reference_sha"], right["reference_job"], right["host"]) != (REFERENCE, 1131, "flux"):
        raise ValueError("Expected the Flux candidate bound to the 1131 reference")
    differences = [key for key in left if key != "config" and right.get(key) != left[key]]
    if differences:
        raise ValueError(f"Matched training identity differs in {differences}")
    return identities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("scorer", "base-eval", "model", "tokenizer", "prompts", "baseline", "candidate"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--layout", choices=("v6", "h8kv4", "h12kv4"), default="v6")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if not args.preflight and (args.output is None or args.output.exists()):
        parser.error("Scoring requires a new --output directory")

    scorer = scorer_module(args.scorer)
    base = scorer.pinned_module(args.base_eval, "t1_broad64_eval", scorer.BASE)
    ref = scorer.pinned_module(args.model, "recurrent_moe", scorer.MODEL)
    tok = Tokenizer.from_str(base.checked(args.tokenizer.read_bytes(), base.PYRA).decode())
    if tok.get_vocab_size() != 16384 or tok.token_to_id("<|endoftext|>") != 1:
        raise ValueError("Invalid Pyra tokenizer")
    prompts = base.render(args.prompts.read_bytes(), tok)
    configs = (ref.Config.haidass(), ref.Config.v6() if args.layout == "v6" else
               ref.Config.haidass(q_heads=8 if args.layout == "h8kv4" else 12, kv_heads=4))
    checkpoints = (args.baseline, args.candidate)
    states = [torch.load(p, map_location="cpu", weights_only=True, mmap=True) for p in checkpoints]
    identities = paired_identity(scorer, *states, configs)
    labels = ("haidass", args.layout)
    if args.preflight:
        counts = {}
        for label, cfg, state in zip(labels, configs, states, strict=True):
            with torch.device("meta"):
                net = scorer.model_for_scoring(ref, cfg, False)
            net.load_state_dict(state["model"], strict=True, assign=True)
            net.head.weight = net.embed.weight
            counts[label] = sum(p.numel() for p in net.parameters())
        print(json.dumps(dict(rows=len(prompts), max_prompt=max(map(len, prompts.values())),
                              context=base.CONTEXT, step=STEP, matched_batches=32, parameters=counts)))
        return

    args.output.mkdir()
    device = "cuda:0"
    for label, checkpoint, cfg, identity, state in zip(labels, checkpoints, configs, identities, states, strict=True):
        started = time.monotonic()
        net = scorer.model_for_scoring(ref, cfg, False)
        net.load_state_dict(state["model"], strict=True)
        net.to(device).eval()
        net.head.weight = net.embed.weight
        torch.cuda.synchronize(device)
        load_seconds = time.monotonic() - started
        started = time.monotonic()
        records = scorer.score(torch, base, net, tok, prompts, False, device)
        envelope = dict(checkpoint=dict(identity, step=STEP, path=str(checkpoint), arm=label),
                        panel_sha256=base.PROMPTS, tokenizer_sha256=base.PYRA, precision="bf16",
                        generated=len(records), context=base.CONTEXT,
                        policy="greedy-eos-or-lf-after-content", records=records,
                        load_seconds=load_seconds, decode_seconds=time.monotonic() - started)
        with (args.output / (label + ".json")).open("x") as out:
            json.dump(envelope, out, ensure_ascii=False, allow_nan=False)
        del net


if __name__ == "__main__":
    main()
