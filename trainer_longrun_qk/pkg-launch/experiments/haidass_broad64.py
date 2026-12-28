"""Score the two completed Haidass 16384 arms on frozen plain-QA Broad64."""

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


def pinned_module(path, name, expected):
    source = path.read_bytes()
    if subprocess.check_output(["zhash", "-"], input=source).decode().split()[0] != expected:
        raise ValueError(f"Wrong {name} source")
    module = ModuleType(name)
    sys.modules[name] = module
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def checkpoint_identity(state, cfg, arm):
    identity = state["identity"]
    if (state["step"] != STEP or identity["pkm"] is not (arm == "on")
            or identity["phrases"] is not False or identity["model_sha"] != MODEL
            or identity["pilot_sha"] != PILOT or identity["stream_revision"] != SOURCE
            or identity["config"] != asdict(cfg)
            or len(identity["train"]) != 128 or len(set(identity["train"])) != 128
            or not identity["cursor_after_4096"] or not identity["cursor_after_16384"]):
        raise ValueError(f"Expected completed 16384 {arm} continuation")
    return identity


def model_for_scoring(ref, cfg, pkm):
    # The sequence limit has no checkpoint parameters. Forward is the original implementation.
    model = ref.RecurrentMoE(replace(cfg, max_seq_len=128), pkm=pkm)
    if cfg.vocab != 16384 or model.head.weight is not model.embed.weight:
        raise ValueError("Expected Pyra tied embeddings")
    return model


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
    parser.add_argument("--root", type=Path, help="Existing directory containing off.pt and on.pt")
    parser.add_argument("--output", type=Path, help="New directory for off.json and on.json")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--preflight", action="store_true", help="Check sources and render without loading or scoring checkpoints")
    args = parser.parse_args()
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
    if args.preflight:
        with torch.device("meta"):
            counts = {arm: sum(p.numel() for p in model_for_scoring(ref, cfg, arm == "on").parameters())
                      for arm in ("off", "on")}
        sizes = [len(ids) for ids in prompts.values()]
        print(json.dumps(dict(rows=len(sizes), min_prompt=min(sizes), max_prompt=max(sizes),
                              context=base.CONTEXT, parameters=counts)))
        return

    if torch.device(args.device).type != "cuda":
        parser.error("Scoring uses CUDA BF16 autocast")
    common = None
    states = {}
    for arm in ("off", "on"):
        checkpoint = args.root / (arm + ".pt")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        identity = checkpoint_identity(state, cfg, arm)
        if common is not None and identity != dict(common, pkm=True):
            raise ValueError("The two continuation identities differ beyond PKM")
        common = identity
        states[arm] = (checkpoint, identity, state["model"])

    args.output.mkdir()
    for arm, (checkpoint, identity, weights) in states.items():
        started = time.monotonic()
        net = model_for_scoring(ref, cfg, identity["pkm"])
        net.load_state_dict(weights, strict=True)
        net.to(args.device).eval()
        net.head.weight = net.embed.weight
        torch.cuda.synchronize(args.device)
        load_seconds = time.monotonic() - started
        started = time.monotonic()
        records = score(torch, base, net, tok, prompts, identity["pkm"], args.device)
        envelope = dict(checkpoint=dict(identity, step=STEP, path=str(checkpoint), arm=arm),
                        panel_sha256=base.PROMPTS, tokenizer_sha256=base.PYRA, precision="bf16",
                        generated=len(records), context=base.CONTEXT,
                        policy="greedy-eos-or-lf-after-content", records=records,
                        load_seconds=load_seconds, decode_seconds=time.monotonic() - started)
        with (args.output / (arm + ".json")).open("x") as out:
            json.dump(envelope, out, ensure_ascii=False, allow_nan=False)
        del net


if __name__ == "__main__":
    main()
