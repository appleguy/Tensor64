"""Compare matched lean checkpoints through the frozen 1136 Broad64 scorer."""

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
SEEDS = {"flux": 181218, "wrx80": 181219}


def scorer_module(path):
    raw = path.read_bytes()
    digest = subprocess.check_output(["zhash", "-"], input=raw).decode().split()[0]
    if digest != SCORER:
        raise ValueError("Expected the frozen 1136 Haidass evaluator")
    scorer = ModuleType("haidass_broad64")
    exec(compile(raw, str(path), "exec"), scorer.__dict__)
    return scorer


def paired_identity(scorer, baseline, candidate, configs, host, *, grouped_only=False):
    identities = [state["identity"] for state in (baseline, candidate)]
    for state, cfg, identity in zip((baseline, candidate), configs, identities, strict=True):
        if state["step"] != STEP:
            raise ValueError(f"Expected lean step {STEP}, found {state['step']}")
        if (identity["config"] != asdict(cfg) or identity["seed"] != SEEDS[host]
                or identity["pkm"] is not False or identity["phrases"] is not False
                or identity["model_sha"] != scorer.MODEL or identity["pilot_sha"] != scorer.PILOT
                or identity["stream_revision"] != scorer.SOURCE or identity["held"] != HELD
                or not identity["cursor_after_4096"]
                or len(identity["train"]) != 32 or len(set(identity["train"])) != 32):
            raise ValueError(f"Expected the matched lean {host} training identity")
    left, right = identities
    if (right["reference_sha"], right["reference_job"], right["host"]) != (REFERENCE, 1131, host):
        raise ValueError(f"Expected the {host} candidate bound to the 1131 reference")
    fields = left.keys() - {"config"}
    if host == "wrx80" or grouped_only:
        if (left["reference_sha"], left["reference_job"], left["host"]) != (REFERENCE, 1131, host):
            raise ValueError(f"Expected both {host} arms bound to the 1131 reference")
        fields = (left.keys() | right.keys()) - {"config", "matched_parameters", "differing_tensors"}
    differences = sorted(key for key in fields if key not in left or key not in right or right[key] != left[key])
    if differences:
        raise ValueError(f"Matched training identity differs in {differences}")
    return identities


def pair_layouts(ref, host, layout):
    configs = {"haidass": ref.Config.haidass(), "v6": ref.Config.v6(),
               "h8kv4": ref.Config.haidass(q_heads=8, kv_heads=4),
               "h12kv4": ref.Config.haidass(q_heads=12, kv_heads=4)}
    control = "v6" if (host, layout) == ("wrx80", "h12kv4") else "haidass"
    labels = ("h12kv4", "h8kv4") if layout == "grouped" else (control, layout)
    return labels, tuple(configs[label] for label in labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("scorer", "base-eval", "model", "tokenizer", "prompts", "baseline", "candidate"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--layout", choices=("v6", "h8kv4", "h12kv4", "grouped"), default="v6",
                        help="Grouped-only Flux expects h12kv4 as baseline and h8kv4 as candidate")
    parser.add_argument("--host", choices=SEEDS, default="flux")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.host == "wrx80" and args.layout in ("v6", "grouped"):
        parser.error("WRX compares h12kv4 against V6 or h8kv4 against Haidass")
    if not args.preflight and (args.output is None or args.output.exists()):
        parser.error("Scoring requires a new --output directory")

    scorer = scorer_module(args.scorer)
    base = scorer.pinned_module(args.base_eval, "t1_broad64_eval", scorer.BASE)
    ref = scorer.pinned_module(args.model, "recurrent_moe", scorer.MODEL)
    tok = Tokenizer.from_str(base.checked(args.tokenizer.read_bytes(), base.PYRA).decode())
    if tok.get_vocab_size() != 16384 or tok.token_to_id("<|endoftext|>") != 1:
        raise ValueError("Invalid Pyra tokenizer")
    prompts = base.render(args.prompts.read_bytes(), tok)
    labels, configs = pair_layouts(ref, args.host, args.layout)
    checkpoints = (args.baseline, args.candidate)
    states = [torch.load(p, map_location="cpu", weights_only=True, mmap=True) for p in checkpoints]
    identities = paired_identity(scorer, *states, configs, args.host, grouped_only=args.layout == "grouped")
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
