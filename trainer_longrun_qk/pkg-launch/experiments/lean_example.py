"""Evaluate only the fixed 1134 prefix on frozen Flux QA2 children or their unadapted parents."""
import argparse
import json
from pathlib import Path
import time
import types

import torch
from tokenizers import Tokenizer


def candidates(args, loader):
    device = "cpu" if args.preflight else "cuda:0"
    if not args.compact:
        jobs = (1135, 1181) if args.parents else (1210, 1204)
        for job, arm in zip(jobs, ("haidass", "h12kv4"), strict=True):
            net, identity = loader.load(job, device=device)
            root = Path(identity["path"]).parent
            original = root / "broad64.json"
            if args.parents:
                original = root / "broad64-endpoint" / ("off.json" if job == 1135 else "h12kv4.json")
            yield job, arm, net, identity, original
            del net
        return

    # Match 1213. Quantize both tied formats from a single untouched FP32 master.
    weights, _, scorer, *_ = loader.sources()
    gg = scorer.pinned_module(args.codec, "compact_eval", weights.COMPACT)
    codec = gg.ReferenceCodec(args.ggml)
    net, identity = loader.load(1210, device="cpu")
    attention, ffn, table = weights.selected(net)
    master = table.detach().clone()
    if args.preflight:
        probe = torch.linspace(-1, 1, 512).reshape(1, 512)
        for kind in weights.KINDS:
            assert not torch.equal(probe, codec.roundtrip(probe, kind))
    else:
        weights.roundtrip(attention + ffn, codec, "q4_k")
        net.to(device).eval()
        net.head.weight = net.embed.weight
        _, _, table = weights.selected(net)
    for kind in weights.KINDS:
        if not args.preflight:
            with torch.no_grad():
                table.copy_(codec.roundtrip(master, kind))
        name = kind + "-tied"
        original = Path(identity["path"]).parent / "compact-endpoint" / (name + ".json")
        yield 1210, name, net, identity, original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("loader", "tokenizer", "prompts", "example", "base-eval"):
        parser.add_argument("--" + key, type=Path, required=True)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--parents", action="store_true")
    variant.add_argument("--compact", action="store_true")
    parser.add_argument("--ggml", type=Path)
    parser.add_argument("--codec", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--output", type=Path)
    args = parser.parse_args()
    loader = types.ModuleType("lean_arc_loader")
    exec(compile(args.loader.read_bytes(), "lean_arc_loader.py", "exec"), loader.__dict__)
    _, _, scorer, *_ = loader.sources()
    base = scorer.pinned_module(args.base_eval, "t1_broad64_eval", scorer.BASE)
    demo = scorer.pinned_module(args.example, "broad64_t1_example",
                                "57f954a940437b993fbce74b9af23c3dd645dc360fb71a956176195c31a7dbb4")
    tok = Tokenizer.from_str(base.checked(args.tokenizer.read_bytes(), base.PYRA).decode())
    plain = base.render(args.prompts.read_bytes(), tok)
    prompts = demo.example_prompts(tok, plain)
    prefix = tok.encode(demo.PREFIX, add_special_tokens=False).ids
    if args.output:
        args.output.mkdir(exist_ok=False)
    for job, arm, net, identity, original in candidates(args, loader):
        control = json.loads(original.read_bytes())
        checkpoint = control["checkpoint"]
        if args.compact and (control["compact_tied"].lower() != arm.split("-")[0]
                             or control["compact_body"] != "q4_K"):
            raise ValueError("Wrong compact control")
        extra = () if args.parents else ("parent_result", "reply_updates")
        for key in ("path", "seed", "step", "train", "held", *extra):
            if identity[key] != checkpoint[key]:
                raise ValueError(f"Different control {key} for {job}")
        if len(plain) != 64 or plain != {r["id"]: r["prompt_ids"] for r in control["records"]}:
            raise ValueError("Plain input mismatch")
        if (control["context"] != 128 or
                control.get("adaptation", {}).get("updates") != (None if args.parents else 1033)):
            raise ValueError("Unexpected control recipe")
        print(job, arm, len(prompts), len(prefix), max(map(len, prompts.values())), flush=True)
        if args.output:
            start = time.monotonic()
            records = scorer.score(torch, base, net, tok, prompts, False, "cuda:0")
            control.pop("load_seconds", None)
            control.pop("tied_quant_seconds", None)
            diagnostic = "lean.parent.example" if args.parents else "lean.qa2.example"
            report = dict(control, diagnostic=diagnostic, prefix=demo.PREFIX,
                          prefix_ids=prefix, source_job=job, decode_seconds=time.monotonic() - start,
                          generated=len(records), records=records)
            (args.output / (arm + ".json")).write_text(json.dumps(report) + "\n")
        del net


if __name__ == "__main__":
    main()

# Tensor64 Training Lead · Codex GPT-6 · 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-dlq.12.53.3
