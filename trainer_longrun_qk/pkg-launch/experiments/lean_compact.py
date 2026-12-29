"""BF16 evaluation of reference GGML-rounded lean continuation checkpoints."""

import argparse
import json
from pathlib import Path
from subprocess import check_output
import time
from types import ModuleType

import torch
from tokenizers import Tokenizer


LEAN = "f4dfb8a674dc2fc62c87bbc42eb38665761ce86d3c661272ed8bf3269ca6a145"
LEAN_LATE = "1ed32118b9609919ac32f73a338e3c21ea1f06da766ad4b285b71d3b755c9fbe"
REPLY_TRAINER = "721592e2212baf3d7baf585849b6866ccf33569920bab5b1a7503d0b2c8b5949"
HAIDASS_REPLY_TRAINER = "e24a0b4b4c0db65a84f356d6fcf43ab4d49655c5766ff17d6ad6d21208afc223"
COMPACT = "e2be5ae6c488bf77acd68ab2444f4aec21b8ea840e602a7fdd9346b4d44b0ef0"
WRX_GGML = "8b7f59d14ec263a95a49db9bb5d3239bf62ea1d1e52550db5e67e62754451d71"
KINDS = ("q6_k", "q4_k")
LATE_ENDPOINTS = {("flux", "h12kv4"), ("wrx80", "haidass"), ("wrx80", "h12kv4")}


def pack_kv(x):
    """One signed 64-lane vector and one stored binary16 scale per token/head."""
    values = x.float()
    scale = (values.abs().amax(-1, keepdim=True) / 127).clamp_min(2**-24).half()
    codes = (values / scale.float()).round().clamp_(-127, 127).to(torch.int8)
    return codes, scale


def unpack_kv(packed, dtype):
    codes, scale = packed
    return (codes.float() * scale.float()).to(dtype)


class KV8Attention:
    """Wrap only the pinned model's functional calls, leaving global torch intact."""

    def __init__(self, functional):
        self.functional = functional
        self.events = []
        self.vectors = 0

    def __getattr__(self, name):
        return getattr(self.functional, name)

    def scaled_dot_product_attention(self, q, k, v, **kwargs):
        if k.shape != v.shape or k.shape != q.shape or k.shape[1::2] != (8, 64):
            raise ValueError("Expected 8/8 K and V at the attention boundary")
        if k.is_cuda:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
        # At this boundary K is rotated, V is mixed and the query stays untouched.
        keys, values = pack_kv(k), pack_kv(v)
        k8, v8 = unpack_kv(keys, k.dtype), unpack_kv(values, v.dtype)
        if k.is_cuda:
            end.record()
            self.events.append((start, end))
        self.vectors += 2 * k.numel() // 64
        return self.functional.scaled_dot_product_attention(q, k8, v8, **kwargs)

    def report(self, records):
        torch.cuda.synchronize()
        prefixes = sum(len(r["prompt_ids"]) * len(r["ids"]) +
                       len(r["ids"]) * (len(r["ids"]) - 1) // 2 for r in records)
        if self.vectors != prefixes * 10 * 8 * 2:
            raise ValueError("Missing KV conversion on some prefix visits")
        return dict(format="symmetric-int8-fp16-scale", lanes=64, scale_floor=2**-24,
                    scope="post-rope K and mixed V, full prefix recompute",
                    capacity_bytes=128*10*8*2*66, vectors=self.vectors,
                    attention_calls=len(self.events),
                    conversion_cuda_ms=sum(a.elapsed_time(b) for a,b in self.events),
                    panel_peak_cuda_allocated=torch.cuda.max_memory_allocated())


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


def endpoint(args, lean, scorer, base, ref, state, reference):
    if args.arm == "off":
        cfg = ref.Config.haidass()
        identity = scorer.checkpoint_identity(state, cfg, "off")
        if identity != dict(reference["common"], pkm=False):
            raise ValueError("Wrong 1135 off checkpoint")
        report = reference
    else:
        _, (cfg,) = lean.pair_layouts(ref, args.host, args.arm, args.step)
        report = json.loads(args.checkpoint.with_name("result.json").read_bytes())
        if args.step == 32768:
            identity = lean.late_identity(state, cfg, args.host, args.arm, report,
                                          reference["common"], args.parent.read_bytes(), base.checked)
        else:
            identity = lean.continuation_identity(state, cfg, args.host, args.arm, report, reference["common"])
    record = report[args.arm][-1]
    native = record["held"]["128"]
    if record["step"] != args.step or native["targets"] != 65536 or native["context"] != 128:
        raise ValueError("Wrong saved native held metrics")
    return cfg, identity, native


def reply_endpoint(args, lean, scorer, ref, state, reference):
    original = args.arm == "haidass"
    trainer_sha = HAIDASS_REPLY_TRAINER if original else REPLY_TRAINER
    short = getattr(args, "short_reply", False)
    if short:
        trainer_sha = "432870874f9d7cd56270d8d94bf17250ec7307a658b32418bd5a411e6bd56757"
    trainer = scorer.pinned_module(args.reply_trainer, "lean_reply", trainer_sha)
    parent_raw = args.parent.read_bytes()
    _, (cfg,) = lean.pair_layouts(ref, "flux", args.arm, 16384)
    identity = state["parent_identity"]
    parent_sha = trainer.digest(parent_raw)
    if original:
        if parent_sha != lean.CONTINUATION or identity != dict(reference["common"], pkm=False):
            raise ValueError("Wrong 1135 Flux Haidass off parent for QA2")
    else:
        lean.continuation_identity(dict(step=16384, identity=identity), cfg, "flux", args.arm,
                                   json.loads(parent_raw), reference["common"])
    report = json.loads(args.checkpoint.with_name("result.json").read_bytes())
    recipe = state["adaptation"]
    expected = dict(stream=trainer.QA2, turns=8261, targets=379141, updates=1033,
                    batch_size=trainer.BATCH, seed=trainer.SEED, peak_lr=trainer.PEAK_LR,
                    warmup=16, schedule="cosine-to-10pct", optimizer="fresh-adamw", betas=[.9, .95],
                    weight_decay=.1, clip=1., balance=.01, context=128, passes=1,
                    labels="answer-and-eos")
    if short:
        expected.update(turns=2596, targets=34204, updates=325, max_reply_including_eos=24)
    parent_checkpoint = "off.pt" if original else "h12kv4.pt"
    metadata = dict(host="flux", arm=args.arm, parent=str(args.parent.with_name(parent_checkpoint)),
                    parent_result=parent_sha, parent_step=16384, adaptation=recipe)
    if (any(state[key] != value or report[key] != value for key, value in metadata.items())
            or recipe != dict(expected, router_padding=recipe["router_padding"])
            or len(report["step_ce_aux_norm"]) != expected["updates"]):
        raise ValueError("Expected a completed matched Flux QA2 continuation")
    optimizer = state["optimizer"]
    slots = optimizer["state"]
    groups = optimizer["param_groups"]
    if (len(groups) != 1 or not slots or set(groups[0]["params"]) != slots.keys()
            or any(slot["step"].item() != expected["updates"] for slot in slots.values())):
        raise ValueError("Incomplete QA2 optimizer state")
    native = report["held"]
    if native["targets"] != 65536 or native["context"] != 128:
        raise ValueError("Wrong saved QA2 held metrics")
    return cfg, dict(identity, reply_updates=recipe["updates"], parent_result=metadata["parent_result"]), native


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("scorer", "lean", "compact", "base-eval", "model", "pilot", "tokenizer",
                "prompts", "ggml", "held-batch", "reference", "checkpoint"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--arm", choices=("off", "haidass", "h12kv4"), required=True)
    parser.add_argument("--host", choices=("flux", "wrx80"), default="flux")
    parser.add_argument("--step", type=int, choices=(16384, 32768), default=16384)
    parser.add_argument("--parent", type=Path, help="Matched 16384 result.json for a continuation")
    parser.add_argument("--reply-trainer", type=Path, help="Pinned layout-specific QA2 trainer for reply.pt")
    parser.add_argument("--short-reply", action="store_true", help="Use the 325-update QA2 short-answer checkpoint")
    parser.add_argument("--kv-int8", action="store_true", help="Only 1282 Q4/Q4 Broad64 with int8 K and V")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.kv_int8 and not (args.short_reply and args.arm == "haidass"):
        parser.error("--kv-int8 requires the Flux 8/8 short child")
    if args.short_reply and not args.reply_trainer:
        parser.error("--short-reply requires --reply-trainer")
    if args.reply_trainer:
        if (args.host != "flux" or args.arm not in ("haidass", "h12kv4")
                or args.step != 16384 or args.parent is None):
            parser.error("QA2 requires the matching Flux 16384 parent receipt")
    elif args.step == 32768:
        if (args.host, args.arm) not in LATE_ENDPOINTS or args.parent is None:
            parser.error("Select a supported 32768 host and arm with --parent")
    elif args.host != "flux" or args.arm == "haidass" or args.parent is not None:
        parser.error("Step 16384 supports Flux off and h12kv4")
    if not args.preflight and (args.output is None or args.output.exists()):
        parser.error("Scoring requires a new --output directory")

    raw = args.lean.read_bytes()
    expected = LEAN_LATE if args.step == 32768 else LEAN
    if check_output(["zhash", "-"], input=raw).decode().split()[0] != expected:
        raise ValueError("Wrong lean endpoint evaluator")
    lean = ModuleType("lean_broad64")
    exec(compile(raw, str(args.lean), "exec"), lean.__dict__)
    scorer = lean.scorer_module(args.scorer)
    base = scorer.pinned_module(args.base_eval, "t1_broad64_eval", scorer.BASE)
    ref = scorer.pinned_module(args.model, "recurrent_moe", scorer.MODEL)
    pilot = scorer.pinned_module(args.pilot, "recurrent_pilot", scorer.PILOT)
    compact = scorer.pinned_module(args.compact, "compact_eval", COMPACT)
    if args.host == "wrx80":
        compact.LIB = WRX_GGML
    codec = compact.ReferenceCodec(args.ggml)
    tok = Tokenizer.from_str(base.checked(args.tokenizer.read_bytes(), base.PYRA).decode())
    if tok.get_vocab_size() != 16384 or tok.token_to_id("<|endoftext|>") != 1:
        raise ValueError("Invalid Pyra tokenizer")
    prompts = base.render(args.prompts.read_bytes(), tok)
    held = torch.frombuffer(bytearray(base.checked(args.held_batch.read_bytes(), lean.HELD)),
                            dtype=torch.int32).reshape(3, 32, 2048)
    reference = json.loads(base.checked(args.reference.read_bytes(), lean.CONTINUATION))
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if args.reply_trainer:
        cfg, identity, native = reply_endpoint(args, lean, scorer, ref, state, reference)
    else:
        cfg, identity, native = endpoint(args, lean, scorer, base, ref, state, reference)
    with torch.device("meta" if args.preflight else "cpu"):
        net = scorer.model_for_scoring(ref, cfg, False)
    net.load_state_dict(state["model"], strict=True, assign=args.preflight)
    net.head.weight = net.embed.weight
    if (args.step == 32768 or args.reply_trainer) and len(state["optimizer"]["state"]) != len(list(net.parameters())):
        raise ValueError("Optimizer state does not cover every model parameter")
    adaptation = state["adaptation"] if args.reply_trainer else None
    del state
    attention, ffn, tied = selected(net)
    body_bytes = sum(w.numel() for w in attention + ffn) // 256 * compact.BLOCK_BYTES["q4_k"]
    if args.kv_int8:
        ref.F = KV8Attention(ref.F)
    if args.preflight:
        if args.kv_int8:
            x = torch.linspace(-1, 1, 1024).reshape(1, 8, 2, 64).bfloat16()
            assert torch.isfinite(ref.F.scaled_dot_product_attention(x, x, x)).all()
            assert ref.F.vectors == 32
        probe = torch.linspace(-1, 1, 512).reshape(1, 512)
        for kind in KINDS:
            assert not torch.equal(probe, codec.roundtrip(probe, kind))
        print(json.dumps(dict(arm=args.arm, step=args.step, prompts=len(prompts), context=128, targets=native["targets"],
                              reply_updates=identity.get("reply_updates"),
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
    if adaptation is not None:
        metrics.update(checkpoint=str(args.checkpoint), adaptation=adaptation,
                       parent_result=identity["parent_result"])
    for kind in (("q4_k",) if args.kv_int8 else KINDS):
        label = kind.replace("_k", "_K")
        start = time.monotonic()
        with torch.no_grad():
            tied.copy_(codec.roundtrip(tied_master, kind))
        torch.cuda.synchronize()
        quant_seconds = time.monotonic() - start
        if args.kv_int8:
            torch.cuda.reset_peak_memory_stats()
        else:
            scores = pilot.evaluate(net, held, 128, cfg.top)
            if scores["targets"] != 65536:
                raise ValueError("Held target count changed")
            metrics[label] = scores
        net.eval()
        start = time.monotonic()
        records = scorer.score(torch, base, net, tok, prompts, False, "cuda:0")
        envelope = dict(checkpoint=dict(identity, step=args.step, path=str(args.checkpoint), arm=args.arm),
                        panel_sha256=base.PROMPTS, tokenizer_sha256=base.PYRA, precision="bf16",
                        generated=len(records), context=base.CONTEXT, records=records,
                        policy="greedy-eos-or-lf-after-content", compact_tied=label, compact_body="q4_K",
                        ggml_library_zhash=compact.LIB, body_compact_bytes=body_bytes,
                        tied_compact_bytes=tied.numel() // 256 * compact.BLOCK_BYTES[kind],
                        tied_quant_seconds=quant_seconds, decode_seconds=time.monotonic() - start)
        if adaptation is not None:
            envelope["adaptation"] = adaptation
        if args.kv_int8:
            envelope["kv_int8"] = ref.F.report(records)
        with (args.output / f"{kind}-tied.json").open("x") as dest:
            json.dump(envelope, dest, ensure_ascii=False, allow_nan=False)
    if not args.kv_int8:
        with (args.output / "held.json").open("x") as dest:
            json.dump(metrics, dest, allow_nan=False)


if __name__ == "__main__":
    main()
