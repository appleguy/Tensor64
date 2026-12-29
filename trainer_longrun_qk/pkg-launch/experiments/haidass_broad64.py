"""Score the paired 16384 Haidass arms or one 32768 continuation on plain-QA Broad64."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import subprocess
import sys
import time
from types import ModuleType


BASE = "274a763b650d46c50762f13b03b5cd6421bc716a6d3e3ce47856be0ea493b9d5"
MODEL = "5f318a341bb7aa7451489488afc6ae4249b88b275cd02e2bfc4f41bf5ef1c4af"
PILOT = "7b8a17a96bcc62ccb05aa10336b441315f6741de09297201ab498508e1e58435"
SOURCE = "2eda2285b88fc873617e5ea18f75089292bb3fd0"
STEP = 16384
ON_24576 = "f0832f902220eb21433d7c384e6a80009b24709f5e22bc74eb9f1ea758c6414b"
LATE_BATCHES = "26127049508dbb6379b119f56eafb68e7b1e2bdbd66a705c26e5759587b793e9"


def pinned_module(path, name, expected):
    source = path.read_bytes()
    if subprocess.check_output(["zhash", "-"], input=source).decode().split()[0] != expected:
        raise ValueError(f"Wrong {name} source")
    module = ModuleType(name)
    sys.modules[name] = module
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def checkpoint_identity(state, cfg, arm, step=STEP, *, steady=False, pkm_until=None, replica=False):
    identity = state["identity"]
    if replica or identity.get("seed") == 181220:
        if not replica or identity.get("seed") != 181220 or "pkm_until" in identity or step != 32768:
            raise ValueError("Wrong independent memory pair")
    if pkm_until is not None or identity.get("pkm_until") == 24576:
        if (pkm_until != 24576 or identity.get("pkm_until") != pkm_until
                or arm != "off" or steady or step != 32768
                or identity.get("pkm_parent_zhash") != ON_24576
                or [(r["arm"], r["start"], r["step"]) for r in state["reports"][-2:]]
                != [("on", STEP, 24576), ("off", 24576, 32768)]):
            raise ValueError("Wrong 1277 final-quarter continuation")
    if (step not in (STEP, 32768) or state["step"] != step or identity["pkm"] is not (arm == "on")
            or identity["phrases"] is not False or identity["model_sha"] != MODEL
            or identity["pilot_sha"] != PILOT or identity["stream_revision"] != SOURCE
            or identity["config"] != asdict(cfg)
            or len(identity["train"]) != step // 128 or len(set(identity["train"])) != step // 128
            or not identity["cursor_after_4096"] or not identity["cursor_after_16384"]):
        raise ValueError(f"Expected completed {step} {arm} continuation")
    if step == 32768:
        late = "".join(identity["train"][128:]).encode()
        schedule = None if steady else dict(start=STEP, stop=step, peak=.0008, end=0., shape="linear")
        if (not identity.get("cursor_after_32768") or identity.get("cooldown") != schedule
                or subprocess.check_output(["zhash", "-"], input=late).decode().split()[0] != LATE_BATCHES):
            raise ValueError("Wrong schedule or training stream")
        if steady and ("cooldown" in identity or "pkm_until" in identity
                       or [g["lr"] for g in state["optimizer"]["param_groups"]] != [.0008]):
            raise ValueError("Expected uninterrupted steady optimizer")
    return identity


def model_for_scoring(ref, cfg, pkm):
    # The sequence limit has no checkpoint parameters. Forward is the original implementation.
    model = ref.RecurrentMoE(replace(cfg, max_seq_len=128), pkm=pkm)
    if cfg.vocab != 16384 or model.head.weight is not model.embed.weight:
        raise ValueError("Expected Pyra tied embeddings")
    return model


def permute_values(torch, net, seed=181218):
    """Reassign complete value rows, leaving no row at its original address."""
    table = net.pkm.values.weight
    if len(table) < 2:
        raise ValueError("Expected at least two memory rows")
    rng = torch.Generator(device="cpu").manual_seed(seed)
    index = torch.arange(len(table))
    while True:
        order = torch.randperm(len(table), generator=rng)
        if not (order == index).any():
            break
    with torch.no_grad():
        table.copy_(table.index_select(0, order.to(table.device)))
    return dict(seed=seed, rows=len(table), fixed_points=0)


def score(torch, base, net, tok, prompts, pkm, device):
    @torch.inference_mode()
    def predict(rows):
        inputs = torch.tensor(rows, dtype=torch.long, device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, _, _ = net(inputs, lexical=False, pkm=pkm)
        return logits[:, -1].argmax(-1).tolist()

    return base.generate(tok, prompts, predict)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base-eval", "model", "tokenizer", "prompts"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--root", type=Path, help="Existing directory containing the selected checkpoints")
    parser.add_argument("--output", type=Path, help="New directory for the selected answer files")
    schedule = parser.add_mutually_exclusive_group()
    schedule.add_argument("--cool-arm", choices=("off", "on"), help="Score one completed cooldown")
    schedule.add_argument("--steady-arm", choices=("off", "on"))
    parser.add_argument("--pkm-until", type=int, choices=(24576,))
    parser.add_argument("--replica", action="store_true")
    parser.add_argument("--memory-control", choices=("bypass", "permuted"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--preflight", action="store_true", help="Check sources and render without loading or scoring checkpoints")
    args = parser.parse_args()
    if args.pkm_until and args.cool_arm != "off":
        parser.error("--pkm-until requires --cool-arm off")
    if args.steady_arm:
        required = "bypass" if args.steady_arm == "on" else None
        if args.memory_control != required:
            parser.error("Steady on requires bypass and steady off has no memory")
    elif args.memory_control and args.cool_arm != "on" and not (
            args.cool_arm is None and args.memory_control == "bypass"):
        parser.error("Only bypass can use the original 16384 on checkpoint")
    selected = args.cool_arm or args.steady_arm
    if args.replica and (not selected or args.pkm_until or
                         args.memory_control != ("bypass" if selected == "on" else None)):
        parser.error("Replica requires never-on or training-only memory at 32768")
    arms = ("on",) if args.memory_control else ((selected,) if selected else ("off", "on"))
    step = 32768 if selected else STEP
    if not args.preflight and (args.root is None or args.output is None):
        parser.error("Scoring requires --root and --output")

    import torch
    from tokenizers import Tokenizer

    base = pinned_module(args.base_eval, "t1_broad64_eval", BASE)
    ref = pinned_module(args.model, "recurrent_moe", MODEL)
    cfg = ref.Config.haidass()
    tok = Tokenizer.from_str(base.checked(args.tokenizer.read_bytes(), base.PYRA).decode())
    if tok.get_vocab_size() != 16384 or tok.token_to_id("<|endoftext|>") != 1:
        raise ValueError("Invalid Pyra tokenizer")
    prompts = base.render(args.prompts.read_bytes(), tok)
    if args.preflight and (not args.memory_control or args.steady_arm or args.replica):
        with torch.device("meta"):
            counts = {arm: sum(p.numel() for p in model_for_scoring(ref, cfg, arm == "on").parameters())
                      for arm in arms}
        sizes = [len(ids) for ids in prompts.values()]
        print(json.dumps(dict(rows=len(sizes), min_prompt=min(sizes), max_prompt=max(sizes),
                              context=base.CONTEXT, parameters=counts)))
        return

    if torch.device(args.device).type != "cuda":
        parser.error("Scoring uses CUDA BF16 autocast")
    common = None
    states = {}
    for arm in arms:
        checkpoint = args.root / (arm + ".pt")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        identity = checkpoint_identity(state, cfg, arm, step, steady=bool(args.steady_arm),
                                       pkm_until=args.pkm_until, replica=args.replica)
        if common is not None and identity != dict(common, pkm=True):
            raise ValueError("The two continuation identities differ beyond PKM")
        common = identity
        states[arm] = (checkpoint, identity, state["model"])

    if args.preflight:
        with torch.device("meta"):
            net = model_for_scoring(ref, cfg, True)
        net.load_state_dict(state["model"], strict=True, assign=True)
        print(json.dumps(dict(rows=len(prompts), step=step, control=args.memory_control,
                              value_rows=len(net.pkm.values.weight))))
        return
    args.output.mkdir()
    for arm, (checkpoint, identity, weights) in states.items():
        started = time.monotonic()
        net = model_for_scoring(ref, cfg, identity["pkm"])
        net.load_state_dict(weights, strict=True)
        extra = {}
        if args.memory_control:
            extra["memory_control"] = args.memory_control
            if args.memory_control == "permuted":
                extra["permutation"] = permute_values(torch, net)
        net.to(args.device).eval()
        net.head.weight = net.embed.weight
        torch.cuda.synchronize(args.device)
        load_seconds = time.monotonic() - started
        started = time.monotonic()
        use_memory = identity["pkm"] and args.memory_control != "bypass"
        records = score(torch, base, net, tok, prompts, use_memory, args.device)
        envelope = dict(checkpoint=dict(identity, step=step, path=str(checkpoint), arm=arm),
                        panel_sha256=base.PROMPTS, tokenizer_sha256=base.PYRA, precision="bf16",
                        generated=len(records), context=base.CONTEXT,
                        policy="greedy-eos-or-lf-after-content", records=records,
                        load_seconds=load_seconds, decode_seconds=time.monotonic() - started, **extra)
        with (args.output / (arm + ".json")).open("x") as out:
            json.dump(envelope, out, ensure_ascii=False, allow_nan=False)
        del net


if __name__ == "__main__":
    main()
