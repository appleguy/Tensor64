"""Score the frozen Broad64 comparison of the two WRX 1191 memory continuations."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess
import sys
import time
from types import ModuleType

import torch
from tokenizers import Tokenizer


SCORER = "4febb790517a0fa60ca765ae512a3dde8fda2a3b54c30a712b94ba590daf755b"
MODEL = "18c29d356355a3d60c9afd8c9910949156291d2e5ac29874d7d82f9b084f0ec3"
PROFILE_SOURCE = "8e4d37cac22c5b429781b2ec0f49b9955b1a04a51a6de44e3c9d05a6f366800d"
PARENT = "bf57594551693871b0e05db43aed2607423bd0f82298cb0597b57e7a4e4432d5"
FRESH = "1163c7c1280663f1b74748b74c72a2f35fad354b2e0d2887da260a8a878b508c"
STREAM = "f40a75b61e49c8a4ffd4ab6ac91e47151ac02f31c5029913d37715dc5e42dbc9"
PARENT_STEP = 32768
LOCAL_STEP = 4096
PROFILE = [2, 2, 4, 4] * 2


def scorer_module(path):
    source = path.read_bytes()
    if subprocess.check_output(["zhash", "-"], input=source).decode().split()[0] != SCORER:
        raise ValueError("Wrong Broad64 scorer")
    module = ModuleType("haidass_broad64")
    sys.modules[module.__name__] = module
    exec(compile(source, "haidass_broad64.py", "exec"), module.__dict__)
    return module


def identity_for(state, arm, cfg, fresh, *, zero_only=False, fast_only=False):
    identity = state["identity"]
    if (state["step"] != LOCAL_STEP or identity["pkm"] is not (arm == "on")
            or identity["phrases"] is not False or identity["seed"] != 181219
            or identity["held"] != fresh["held"] or identity["model_sha"] != MODEL
            or identity["train"] != fresh["train"] or identity["stream"] != STREAM
            or identity["parent_job"] != 1191 or identity["parent_step"] != PARENT_STEP
            or identity["parent_result"] != PARENT or identity["profile"] != "late4"
            or identity["layer_fanout"] != PROFILE or identity["reply_sha"] != PROFILE_SOURCE
            or identity["cursor_after_32768"] != fresh["start"]
            or identity["cursor_after_36864"] != fresh["end"]
            or identity["config"] != asdict(cfg)
            or (zero_only and (identity.get("value_init") != "zero" or cfg.pkm_placement != "early"))
            or identity.get("value_lr_scale", 1) != (4 if fast_only else 1)
            or (fast_only and (cfg.pkm_placement != "late" or identity.get("value_init") == "zero"))
            or (cfg.pkm_placement == "early+late" and "value_init" in identity)
            or state["reports"][-1]["step"] != LOCAL_STEP
            or state["reports"][-1]["arm"] != arm):
        raise ValueError(f"Unexpected {arm} checkpoint identity")
    return identity


def scoring_net(scorer, ref, reply, cfg, pkm, weights=None):
    net = scorer.model_for_scoring(ref, cfg, pkm)
    if weights is not None:
        net.load_state_dict(weights, strict=True)
    if reply.install_profile(net, "late4") != PROFILE:
        raise ValueError("Wrong recurrent fanout profile")
    return net


def continued_parent(state, path, arm):
    report = json.loads(path.with_name("result.json").read_bytes())
    identity = state["identity"]
    old_train, fresh_train = identity["train"][:32], identity["train"][32:]
    end = identity["cursor_after_8192"]
    start = identity["cursor_after_36864"]
    if (state["step"] != 8192 or identity != report["common"]
            or state["reports"] != report[arm]
            or state["reports"][-1]["step"] != 8192 or state["reports"][-1]["arm"] != arm
            or (report["first_batch"], report["last_batch"]) != (289, 320)
            or len(fresh_train) != 32 or len(set(fresh_train) - set(old_train)) != 32
            or end.keys() != start.keys() or any(end[d][0] <= start[d][0] for d in start)):
        raise ValueError("Unexpected completed continuation")
    original = {k: v for k, v in identity.items() if k != "cursor_after_8192"}
    original["train"] = old_train
    return dict(step=LOCAL_STEP, identity=original,
                reports=[r for r in state["reports"] if r["step"] <= LOCAL_STEP])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("scorer", "base-eval", "model", "reply", "tokenizer", "prompts",
                "parent-result", "fresh-receipt"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("off", "on", "output"):
        parser.add_argument("--" + key, type=Path)
    companion = parser.add_mutually_exclusive_group()
    companion.add_argument("--late-only", action="store_true",
                           help="Score the late PKM checkpoint and its bypass")
    companion.add_argument("--zero-only", action="store_true",
                           help="Score the early PKM checkpoint with zero-initialized values and its bypass")
    companion.add_argument("--fast-only", action="store_true",
                           help="Score the late PKM checkpoint with 4x value learning rate and its bypass")
    companion.add_argument("--both-only", action="store_true",
                           help="Score the shared-bank early+late checkpoint and its bypass")
    companion.add_argument("--off-only", action="store_true",
                           help="Score only the no-memory continuation")
    parser.add_argument("--continued", action="store_true", help="Score the completed batch 320 endpoint")
    parser.add_argument("--preflight", action="store_true",
                        help="Render prompts and validate model/profile shapes without generation")
    args = parser.parse_args()
    on_only = args.late_only or args.zero_only or args.fast_only or args.both_only
    if on_only and args.off is not None:
        parser.error("Companion evaluation uses only --on")
    if args.off_only and (not args.continued or args.on is not None):
        parser.error("--off-only requires --continued and uses only --off")
    if args.continued and not (args.off_only or on_only):
        parser.error("Select the continuation arm explicitly")
    if not (on_only or args.off_only) and (args.off is None) != (args.on is None):
        parser.error("Checkpoint checks require both --off and --on")
    checkpoint = args.off if args.off_only else args.on
    if not args.preflight and (checkpoint is None or args.output is None):
        parser.error("Scoring requires checkpoint input and --output")
    step = 8192 if args.continued else LOCAL_STEP

    scorer = scorer_module(args.scorer)
    base = scorer.pinned_module(args.base_eval, "t1_broad64_eval", scorer.BASE)
    ref = scorer.pinned_module(args.model, "recurrent_moe", MODEL)
    reply = scorer.pinned_module(args.reply, "lean_reply", PROFILE_SOURCE)
    tok = Tokenizer.from_str(base.checked(args.tokenizer.read_bytes(), base.PYRA).decode())
    if tok.get_vocab_size() != 16384 or tok.token_to_id("<|endoftext|>") != 1:
        raise ValueError("Invalid Pyra tokenizer")
    prompts = base.render(args.prompts.read_bytes(), tok)
    parent_result = json.loads(base.checked(args.parent_result.read_bytes(), PARENT))
    parent = parent_result["common"]
    fresh = json.loads(base.checked(args.fresh_receipt.read_bytes(), FRESH))
    if (fresh["parent"] != PARENT or fresh["start"] != parent["cursor_after_32768"]
            or fresh["held"] != parent["held"] or (fresh["first_batch"], fresh["last_batch"]) != (257, 288)):
        raise ValueError("Fresh stream does not extend the frozen parent")
    cfg = ref.Config(**parent_result["configs"]["h12kv4"])
    if on_only:
        placement = "early+late" if args.both_only else "early" if args.zero_only else "late"
        cfg = replace(cfg, pkm_placement=placement)
    if args.both_only:
        cfg = replace(cfg, pkm_heads=4, picks=4)
    checkpoints = {}
    if not on_only:
        checkpoints["off"] = args.off
    if not args.off_only:
        checkpoints["on"] = args.on
    states = {}
    if checkpoint is not None:
        for arm, path in checkpoints.items():
            state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            original = continued_parent(state, path, arm) if args.continued else state
            identity_for(original, arm, cfg, fresh, zero_only=args.zero_only, fast_only=args.fast_only)
            states[arm] = (state["identity"], state["model"])
        if not (on_only or args.off_only) and states["on"][0] != dict(states["off"][0], pkm=True):
            raise ValueError("Checkpoint identities differ beyond PKM")
    if args.preflight:
        params = {}
        for arm in checkpoints:
            with torch.device("meta"):
                net = scoring_net(scorer, ref, reply, cfg, arm == "on")
            if states:
                net.load_state_dict(states[arm][1], strict=True, assign=True)
                net.head.weight = net.embed.weight
            params[arm] = sum(p.numel() for p in net.parameters())
        print(json.dumps(dict(step=step, parent_step=PARENT_STEP, cumulative_step=PARENT_STEP + step,
                              profile=PROFILE, pkm_placement=cfg.pkm_placement,
                              pkm_heads=cfg.pkm_heads, picks=cfg.picks,
                              context=base.CONTEXT, parameters=params,
                              prompts=len(prompts), min_prompt=min(map(len, prompts.values())),
                              max_prompt=max(map(len, prompts.values())), checked_states=bool(states))))
        return

    args.output.mkdir()
    for arm, path in checkpoints.items():
        identity, weights = states[arm]
        started = time.monotonic()
        net = scoring_net(scorer, ref, reply, cfg, identity["pkm"], weights).cuda().eval()
        net.head.weight = net.embed.weight
        torch.cuda.synchronize()
        load_seconds = time.monotonic() - started
        variants = ((arm, True), ("bypass", False)) if arm == "on" else ((arm, False),)
        for label, pkm in variants:
            started = time.monotonic()
            records = scorer.score(torch, base, net, tok, prompts, pkm, "cuda:0")
            envelope = dict(checkpoint=dict(identity, step=step, cumulative_step=PARENT_STEP + step,
                                            path=str(path), arm=arm,
                                            layer_fanout=PROFILE),
                            panel_sha256=base.PROMPTS, tokenizer_sha256=base.PYRA, precision="bf16",
                            context=base.CONTEXT, generated=len(records), records=records,
                            policy="greedy-eos-or-lf-after-content", load_seconds=load_seconds,
                            decode_seconds=time.monotonic() - started)
            if label == "bypass":
                envelope["memory_control"] = "bypass"
            with (args.output / (label + ".json")).open("x") as out:
                json.dump(envelope, out, ensure_ascii=False, allow_nan=False)
        del net


if __name__ == "__main__":
    main()
