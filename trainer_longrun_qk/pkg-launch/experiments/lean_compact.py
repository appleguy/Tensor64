"""Flux BF16 evaluation of reference GGML-rounded lean 16384 checkpoints."""

import argparse
import json
from pathlib import Path
from subprocess import check_output
import time
from types import ModuleType

import torch
from tokenizers import Tokenizer


LEAN = "f4dfb8a674dc2fc62c87bbc42eb38665761ce86d3c661272ed8bf3269ca6a145"
COMPACT = "e2be5ae6c488bf77acd68ab2444f4aec21b8ea840e602a7fdd9346b4d44b0ef0"
KINDS = ("q6_k", "q4_k")


def selected(net):
    tied = net.embed.weight
    if (net.head.weight is not tied or tied.shape != (16384, 512)
            or net.pkm is not None or net.lexical is not None):
        raise ValueError("Expected a lean model with tied Pyra weights")
    attention, ffn = [], []
    for block in (net.entry, *net.core, net.exit):
        attention.extend((block.attn.qkv.weight, block.attn.out.weight))
        for mlp in (block.experts if hasattr(block, "experts") else (block.dense,)):
            ffn.extend((mlp.gate_up.weight, mlp.down.weight))
    weights = [*attention, *ffn, tied]
    if (len(attention) != 12 or len(ffn) != 132 or len({id(w) for w in weights}) != len(weights)
            or any(w.dtype != torch.float32 or w.ndim != 2 or w.shape[-1] % 256 for w in weights)):
        raise ValueError("Unexpected master matrix layout")
    return attention, ffn, tied


@torch.no_grad()
def roundtrip(weights, codec, kind):
    for weight in weights:
        weight.copy_(codec.roundtrip(weight, kind))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("scorer", "lean", "compact", "base-eval", "model", "pilot", "tokenizer",
                "prompts", "ggml", "held-batch", "reference", "checkpoint"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--arm", choices=("off", "h12kv4"), required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if not args.preflight and (args.output is None or args.output.exists()):
        parser.error("Scoring requires a new --output directory")

    raw = args.lean.read_bytes()
    if check_output(["zhash", "-"], input=raw).decode().split()[0] != LEAN:
        raise ValueError("Wrong lean endpoint evaluator")
    lean = ModuleType("lean_broad64")
    exec(compile(raw, str(args.lean), "exec"), lean.__dict__)
    scorer = lean.scorer_module(args.scorer)
    base = scorer.pinned_module(args.base_eval, "t1_broad64_eval", scorer.BASE)
    ref = scorer.pinned_module(args.model, "recurrent_moe", scorer.MODEL)
    pilot = scorer.pinned_module(args.pilot, "recurrent_pilot", scorer.PILOT)
    compact = scorer.pinned_module(args.compact, "compact_eval", COMPACT)
    codec = compact.ReferenceCodec(args.ggml)
    tok = Tokenizer.from_str(base.checked(args.tokenizer.read_bytes(), base.PYRA).decode())
    if tok.get_vocab_size() != 16384 or tok.token_to_id("<|endoftext|>") != 1:
        raise ValueError("Invalid Pyra tokenizer")
    prompts = base.render(args.prompts.read_bytes(), tok)
    held = torch.frombuffer(bytearray(base.checked(args.held_batch.read_bytes(), lean.HELD)),
                            dtype=torch.int32).reshape(3, 32, 2048)
    reference = json.loads(base.checked(args.reference.read_bytes(), lean.CONTINUATION))
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if args.arm == "off":
        cfg = ref.Config.haidass()
        identity = scorer.checkpoint_identity(state, cfg, "off")
        if identity != dict(reference["common"], pkm=False):
            raise ValueError("Wrong 1135 off checkpoint")
        report = reference
    else:
        cfg = ref.Config.haidass(q_heads=12, kv_heads=4)
        report = json.loads(args.checkpoint.with_name("result.json").read_bytes())
        identity = lean.continuation_identity(state, cfg, "flux", args.arm, report, reference["common"])
    native = report[args.arm][-1]["held"]["128"]
    if report[args.arm][-1]["step"] != 16384 or native["targets"] != 65536 or native["context"] != 128:
        raise ValueError("Wrong saved native held metrics")
    with torch.device("meta" if args.preflight else "cpu"):
        net = scorer.model_for_scoring(ref, cfg, False)
    net.load_state_dict(state["model"], strict=True, assign=args.preflight)
    net.head.weight = net.embed.weight
    attention, ffn, tied = selected(net)
    body_bytes = sum(w.numel() for w in attention + ffn) // 256 * compact.BLOCK_BYTES["q4_k"]
    if args.preflight:
        probe = torch.linspace(-1, 1, 512).reshape(1, 512)
        for kind in KINDS:
            assert not torch.equal(probe, codec.roundtrip(probe, kind))
        print(json.dumps(dict(arm=args.arm, prompts=len(prompts), context=128, targets=native["targets"],
                              attention_matrices=len(attention), ffn_matrices=len(ffn),
                              body_compact_bytes=body_bytes)))
        return

    args.output.mkdir()
    tied_master = tied.detach().clone()
    start = time.monotonic()
    roundtrip(attention + ffn, codec, "q4_k")
    body_seconds = time.monotonic() - start
    net.to("cuda:0").eval()
    net.head.weight = net.embed.weight
    _, _, tied = selected(net)
    held = held.cuda()
    metrics = dict(native_saved=native, body_quant_seconds=body_seconds, held_sha256=lean.HELD)
    for kind in KINDS:
        label = kind.replace("_k", "_K")
        start = time.monotonic()
        with torch.no_grad():
            tied.copy_(codec.roundtrip(tied_master, kind))
        torch.cuda.synchronize()
        quant_seconds = time.monotonic() - start
        scores = pilot.evaluate(net, held, 128, cfg.top)
        if scores["targets"] != 65536:
            raise ValueError("Held target count changed")
        metrics[label] = scores
        net.eval()
        start = time.monotonic()
        records = scorer.score(torch, base, net, tok, prompts, False, "cuda:0")
        envelope = dict(checkpoint=dict(identity, step=16384, path=str(args.checkpoint), arm=args.arm),
                        panel_sha256=base.PROMPTS, tokenizer_sha256=base.PYRA, precision="bf16",
                        generated=len(records), context=base.CONTEXT, records=records,
                        policy="greedy-eos-or-lf-after-content", compact_tied=label, compact_body="q4_K",
                        ggml_library_zhash=compact.LIB, body_compact_bytes=body_bytes,
                        tied_compact_bytes=tied.numel() // 256 * compact.BLOCK_BYTES[kind],
                        tied_quant_seconds=quant_seconds, decode_seconds=time.monotonic() - start)
        with (args.output / f"{kind}-tied.json").open("x") as dest:
            json.dump(envelope, dest, ensure_ascii=False, allow_nan=False)
    with (args.output / "held.json").open("x") as dest:
        json.dump(metrics, dest, allow_nan=False)


if __name__ == "__main__":
    main()
