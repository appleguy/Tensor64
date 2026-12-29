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
CONTINUATION = "d580cafb1c3ed8a51e7fe8280b7e1e71c002b4f39609c0722314897d845cd071"
LATE_BATCHES = "26127049508dbb6379b119f56eafb68e7b1e2bdbd66a705c26e5759587b793e9"
PARENTS = {
    ("wrx80", "haidass"): "609a63e49a474d9b7c9c882f09f37adc72dc7062edc019e85448a69a9440bc03",
    ("wrx80", "h12kv4"): "ea62d87fa9570684c3f30cd73ecb1d0d4759258520c06b35393e61e629b6e4c8",
    ("flux", "h12kv4"): "609444171ea7c78aa9b29712f0bafea113e7cf94d1361fd6107f6df4fe3c7920",
}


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


def continuation_identity(state, cfg, host, layout, report, reference):
    if (state["step"] != 16384 or report[layout][-1]["step"] != 16384
            or report["parent_result"] != PARENTS[host, layout]
            or report["reference_result"] != CONTINUATION):
        raise ValueError("Expected the completed matched 16384 lean continuation")
    identity = state["identity"]
    if (identity != dict(report["common"], config=report["configs"][layout])
            or identity["config"] != asdict(cfg) or identity["host"] != host
            or identity["seed"] != SEEDS[host] or identity["pkm"] is not False
            or identity["phrases"] is not False or identity["reference_sha"] != REFERENCE
            or identity["reference_job"] != 1131):
        raise ValueError("Unexpected lean continuation identity")
    fields = ("train", "held", "cursor_after_4096", "cursor_after_16384", "optimizer",
              "stream_revision", "model_sha", "pilot_sha", "steps_per_batch", "rows",
              "micro", "train_length", "precision", "balance")
    if len(identity["train"]) != 128 or any(identity[k] != reference[k] for k in fields):
        raise ValueError("Continuation does not match the 1135 training stream and recipe")
    return identity


def late_identity(state, cfg, host, layout, report, reference, parent_raw, checked, *, cool=False):
    parent = json.loads(parent_raw)
    parent_identity = dict(parent["common"], config=parent["configs"][layout])
    continuation_identity(dict(step=16384, identity=parent_identity),
                          cfg, host, layout, parent, reference)
    parent_sha = subprocess.check_output(["zhash", "-"], input=parent_raw).decode().split()[0]
    reports = report[layout]
    if (state["step"] != 32768 or report["parent_result"] != parent_sha
            or report["reference_result"] != CONTINUATION
            or report["configs"][layout] != asdict(cfg)
            or reports != state["reports"] or reports[:-2] != parent[layout]
            or [(r["start"], r["step"]) for r in reports[-2:]] != [(16384, 24576), (24576, 32768)]):
        raise ValueError("Expected the completed 32768 continuation from this 16384 parent")
    identity = state["identity"]
    batches = report["common"]["train"]
    cursor = report["common"]["cursor_after_32768"]
    prior = parent_identity["cursor_after_16384"]
    expected = dict(parent_identity, train=batches, cursor_after_32768=cursor)
    if cool:
        if host != "flux" or layout != "h12kv4":
            raise ValueError("Expected the Flux 12/4 cooldown")
        expected["cooldown"] = dict(start=16384, stop=32768, peak=.0008, end=0., shape="linear")
    if (identity != expected or identity != dict(report["common"], config=asdict(cfg))
            or len(batches) != 256 or len(set(batches)) != 256
            or batches[:128] != parent_identity["train"] or cursor.keys() != prior.keys()
            or any(len(cursor[k]) != 3 or cursor[k][0] <= prior[k][0] for k in prior)):
        raise ValueError("Unexpected 32768 training identity, batch pins or end cursor")
    checked("".join(batches[128:]).encode(), LATE_BATCHES)
    optimizer = state["optimizer"]
    slots = optimizer["state"]
    groups = optimizer["param_groups"]
    if (len(groups) != 1 or not slots or set(groups[0]["params"]) != slots.keys()
            or any(slot["step"].item() != 32768 for slot in slots.values())):
        raise ValueError("Incomplete 32768 optimizer state")
    group = groups[0]
    if (group["lr"], group["betas"], group["weight_decay"], group["fused"]) != (
            0. if cool else 8e-4, (.9, .95), .1, True):
        raise ValueError("Unexpected 32768 AdamW recipe")
    return identity


def pair_layouts(ref, host, layout, step=STEP):
    configs = {"haidass": ref.Config.haidass(), "v6": ref.Config.v6(),
               "h8kv4": ref.Config.haidass(q_heads=8, kv_heads=4),
               "h12kv4": ref.Config.haidass(q_heads=12, kv_heads=4)}
    control = "v6" if (host, layout) == ("wrx80", "h12kv4") else "haidass"
    labels = (layout,) if step != STEP else (
        ("h12kv4", "h8kv4") if layout == "grouped" else (control, layout))
    return labels, tuple(configs[label] for label in labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("scorer", "base-eval", "model", "tokenizer", "prompts", "candidate"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--reference", type=Path, help="Pinned 1135 result.json for continuations")
    parser.add_argument("--parent", type=Path, help="Matched 16384 result.json for step 32768")
    parser.add_argument("--step", type=int, choices=(STEP, 16384, 32768), default=STEP)
    parser.add_argument("--cool", action="store_true")
    parser.add_argument("--layout", choices=("v6", "h8kv4", "h12kv4", "grouped", "haidass"), default="v6",
                        help="Grouped-only Flux expects h12kv4 as baseline and h8kv4 as candidate")
    parser.add_argument("--host", choices=SEEDS, default="flux")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    endpoint = args.step != STEP
    if args.cool and (args.step != 32768 or args.host != "flux" or args.layout != "h12kv4"):
        parser.error("--cool requires the Flux 12/4 endpoint at 32768")
    if (args.parent is not None) != (args.step == 32768):
        parser.error("--parent is required for step 32768 only")
    if endpoint:
        if (args.host, args.layout) not in PARENTS or args.baseline is not None or args.reference is None:
            parser.error("Select one supported continuation endpoint and its --reference")
    elif (args.baseline is None or args.reference is not None or args.layout == "haidass"
          or args.host == "wrx80" and args.layout in ("v6", "grouped")):
        parser.error("Use a supported 4096 layout with --baseline")
    if not args.preflight and (args.output is None or args.output.exists()):
        parser.error("Scoring requires a new --output directory")

    scorer = scorer_module(args.scorer)
    base = scorer.pinned_module(args.base_eval, "t1_broad64_eval", scorer.BASE)
    ref = scorer.pinned_module(args.model, "recurrent_moe", scorer.MODEL)
    tok = Tokenizer.from_str(base.checked(args.tokenizer.read_bytes(), base.PYRA).decode())
    if tok.get_vocab_size() != 16384 or tok.token_to_id("<|endoftext|>") != 1:
        raise ValueError("Invalid Pyra tokenizer")
    prompts = base.render(args.prompts.read_bytes(), tok)
    labels, configs = pair_layouts(ref, args.host, args.layout, args.step)
    checkpoints = (args.candidate,) if endpoint else (args.baseline, args.candidate)
    states = [torch.load(p, map_location="cpu", weights_only=True, mmap=True) for p in checkpoints]
    if endpoint:
        reference = json.loads(base.checked(args.reference.read_bytes(), CONTINUATION))["common"]
        report = json.loads(args.candidate.with_name("result.json").read_bytes())
        if args.step == 32768:
            identity = late_identity(states[0], configs[0], args.host, args.layout, report,
                                     reference, args.parent.read_bytes(), base.checked, cool=args.cool)
        else:
            identity = continuation_identity(states[0], configs[0], args.host, args.layout, report, reference)
        identities = [identity]
    else:
        identities = paired_identity(scorer, *states, configs, args.host, grouped_only=args.layout == "grouped")
    if args.preflight:
        counts = {}
        for label, cfg, state in zip(labels, configs, states, strict=True):
            with torch.device("meta"):
                net = scorer.model_for_scoring(ref, cfg, False)
            net.load_state_dict(state["model"], strict=True, assign=True)
            net.head.weight = net.embed.weight
            if args.step == 32768 and len(state["optimizer"]["state"]) != len(list(net.parameters())):
                raise ValueError("Optimizer state does not cover every model parameter")
            counts[label] = sum(p.numel() for p in net.parameters())
        print(json.dumps(dict(rows=len(prompts), max_prompt=max(map(len, prompts.values())),
                              context=base.CONTEXT, step=args.step,
                              matched_batches=len(identities[0]["train"]), parameters=counts)))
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
        envelope = dict(checkpoint=dict(identity, step=args.step, path=str(checkpoint), arm=label),
                        panel_sha256=base.PROMPTS, tokenizer_sha256=base.PYRA, precision="bf16",
                        generated=len(records), context=base.CONTEXT,
                        policy="greedy-eos-or-lf-after-content", records=records,
                        load_seconds=load_seconds, decode_seconds=time.monotonic() - started)
        with (args.output / (label + ".json")).open("x") as out:
            json.dump(envelope, out, ensure_ascii=False, allow_nan=False)
        del net


if __name__ == "__main__":
    main()
