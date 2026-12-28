"""Off-path T1 training probe with packed causal attention.

Use the public Transformers attention and mask interfaces. During a training
forward each physical group receives its own contiguous document boundaries
from the original CPU position plane. Held evaluation stays on ordinary SDPA.
No data, optimizer, checkpoint, or production trainer files are changed.

https://huggingface.co/docs/transformers/attention_interface
https://github.com/pytorch/pytorch/blob/main/torch/nn/attention/varlen.py
"""
import argparse
import json
import math
from pathlib import Path
import time
import subprocess
import types

import numpy as np
import torch
from torch.nn.attention.varlen import varlen_attn
import transformers
from transformers import AttentionInterface
from transformers.masking_utils import AttentionMaskInterface

NAME = "t1_packed_varlen"
TRAINER = "8c3866dc1a6164133986e6b8c161adf45fa443e2ef2672355c27c54d9af08671"
MICRO = 4


def layouts(positions, device, micro=MICRO):
    """One transfer supplies query and key boundaries for every physical group."""
    rows, width = positions.shape
    if positions.device.type != "cpu" or rows % micro or not rows or not width:
        raise ValueError("Need complete CPU position groups")
    pos = positions.numpy()
    if np.any(pos[:, 0]) or np.any((pos[:, 1:] != 0) & (np.diff(pos, axis=1) != 1)):
        raise ValueError("Expected positions starting at zero and advancing by one or resetting")
    groups = pos.reshape(-1, micro * width)
    packed, spans = [], []
    offset = 0
    for group in groups:
        cu = np.append(np.flatnonzero(group == 0), group.size)
        packed.append(cu)
        spans.append((offset, offset + len(cu), int(np.diff(cu).max())))
        offset += len(cu)
    data = torch.from_numpy(np.concatenate(packed).astype(np.int32)).to(device, non_blocking=True)
    return [(data[begin:end], longest) for begin, end, longest in spans]


def no_dense_mask(attention_mask=None, **kwargs):
    if attention_mask is not None:
        raise ValueError("T1 packed groups are unpadded")
    return None


def packed_attention(module, query, key, value, attention_mask, *, t1_layout=None,
                     dropout=0., sliding_window=None, scaling=None, **kwargs):
    if (not module.training or t1_layout is None or dropout or sliding_window is not None
            or attention_mask is not None or scaling not in (None, query.size(-1) ** -.5)
            or query.size(2) != key.size(2)):
        raise ValueError("Expected unpadded full T1 train attention without a cache")
    cu, longest = t1_layout
    # RoPE promotes Q/K to FP32 on this stack. SDPA autocasts its arguments,
    # but the custom varlen operator dispatches the received dtypes directly.
    if value.dtype != torch.bfloat16:
        raise ValueError("T1 expects BF16 attention under autocast")
    q, k, v = (x.to(value.dtype).transpose(1, 2).flatten(0, 1) for x in (query, key, value))
    result = varlen_attn(q, k, v, cu, cu, longest, longest, window_size=(-1, 0), enable_gqa=True)
    return result.view(query.size(0), query.size(2), query.size(1), query.size(3)), None


def register():
    AttentionInterface.register(NAME, packed_attention)
    AttentionMaskInterface.register(NAME, no_dense_mask)


class Packed(torch.nn.Module):
    """Add the next layout to each unchanged call from T1.backward_batch."""

    def __init__(self, model, plans):
        super().__init__()
        self.base = model
        self.plans = plans
        self.used = 0

    def forward(self, ids, **kwargs):
        plan = self.plans[self.used]
        self.used += 1
        return self.base(ids, t1_layout=plan, **kwargs)


def isolate(model, sample, packed):
    """Test one real inner boundary, outside input changes and localized dInput.

    Use only the backbone. The auxiliary balance intentionally couples tokens.
    """
    device = next(model.parameters()).device
    pos = sample[2]
    inner = torch.nonzero(pos[:, 1:] == 0)
    if not len(inner):
        raise ValueError("Need a group with a document split")
    row, cut = inner[0].tolist()
    start = cut + 1
    next_reset = torch.nonzero(pos[row, start + 1:] == 0).flatten()
    length = int(next_reset[0]) + 1 if len(next_reset) else pos.size(1) - start
    target = start + length // 2
    keep = torch.zeros_like(pos, dtype=torch.bool)
    keep[row, start:target + 1] = True
    kw = dict(position_ids=pos.to(device, dtype=torch.int64), use_cache=False)
    if packed:
        kw["t1_layout"] = layouts(pos, device)[0]
    old = sample[0].long()
    changed = torch.where(keep, old, (old + 1) % model.config.vocab_size)
    calls = []
    observations = []
    capture = True

    def record(module, args, keys, out):
        if isinstance(out, tuple):
            # Attention before each MoE. Record the actual rotary inputs and mask.
            if capture:
                calls.append((module, dict(keys, hidden_states=keys["hidden_states"].detach())))
            out = out[0]
        observations.append(out[row, target].detach().clone())

    first = model.model.layers[0]
    hooks = [layer.self_attn.register_forward_hook(record, with_kwargs=True)
             for layer in model.model.layers]
    hooks.append(first.mlp.register_forward_hook(record, with_kwargs=True))
    try:
        def response(ids):
            with torch.autocast(device.type, dtype=torch.bfloat16):
                x = model.get_input_embeddings()(ids.to(device)).detach().requires_grad_()
                y = model.model(inputs_embeds=x, **kw).last_hidden_state[row, target]
            return y, x

        y, x = response(old)
        seen = len(observations)
        capture = False
        dx, = torch.autograd.grad(y[0], x)
        y = y.detach()
        repeat = response(old)[0].detach()
        z = response(changed)[0].detach()
    finally:
        for h in hooks:
            h.remove()
    if not dx[row, start:target + 1].any() or not dx.isfinite().all():
        raise RuntimeError("No usable input gradient")
    dx[row, start:target + 1].zero_()
    if dx.any() or not torch.equal(observations[0], observations[2 * seen]):
        raise RuntimeError("Cross-boundary influence at first attention or full input gradient")
    if len(calls) != len(model.model.layers):
        raise RuntimeError("Missing attention observations")

    # Changing unrelated tokens can change the row counts of the routed
    # GEMMs. Probe each attention layer directly, keeping its visible inputs
    # fixed, rather than attributing downstream arithmetic drift to attention.
    visible = keep.to(device).unsqueeze(-1)
    for attn, keys in calls:
        h = keys["hidden_states"].detach().requires_grad_()
        other = torch.where(visible, h.detach(), -h.detach()).requires_grad_()
        with torch.autocast(device.type, dtype=torch.bfloat16):
            a = attn(**dict(keys, hidden_states=h))[0][row, target]
            b = attn(**dict(keys, hidden_states=other))[0][row, target]
        grad, = torch.autograd.grad(a[0], h)
        if not torch.equal(a, b) or not grad[row, start:target + 1].any():
            raise RuntimeError("Attention forward leaked or gradient was absent")
        grad[row, start:target + 1].zero_()
        if grad.any():
            raise RuntimeError("Attention gradient crossed a boundary")
    return dict(row=row, start=start, target=target, outside_gradient=0, attention_change=0,
                layers=len(calls), first_moe_delta=float((observations[1]-observations[2*seen+1]).abs().max()),
                first_moe_repeat=float((observations[1]-observations[seen+1]).abs().max()),
                final_repeat=float((y-repeat).abs().max()), final_delta=float((y-z).abs().max()))


def run_batch(t1, model, cpu, packed, opt=None, step=None):
    """Synchronized time includes transfers, segmentation, loss and backward."""
    device = next(model.parameters()).device
    model.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    begin = time.perf_counter()
    batch = cpu.to(device, dtype=torch.int64)
    net = Packed(model, layouts(cpu[2], batch.device)) if packed else model
    if opt is None:
        stats, _ = t1.backward_batch(net, batch, MICRO, True)
        values = dict(loss=stats[0].item(), aux=stats[1].item())
    else:
        values = t1.train_step(net, opt, batch, step, micro=MICRO, layer_aux=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - begin
    if packed and net.used != len(net.plans):
        raise RuntimeError("Unused segments")
    if not all(math.isfinite(x) for x in values.values()):
        raise RuntimeError("Nonfinite step")
    peak = torch.cuda.max_memory_allocated() if device.type == "cuda" else None
    return dict(**values, seconds=seconds, peak_bytes=peak)


def synthetic(t1, model, rows):
    """Time a two-block T1 on random IDs with actual packing and balance groups."""
    pos = torch.stack([torch.cat([torch.arange(n, dtype=torch.int32) for n in r])
                       for r in rows])
    if pos.shape != (128, 2048):
        raise ValueError("Expected the full T1 step geometry")
    ids = torch.randint(8, 16384, (128, 2048), dtype=torch.int32)
    labels = ids.roll(-1, 1)
    labels[:, :-1].masked_fill_(pos[:, 1:] == 0, 1)
    labels[:, -1] = 1
    cpu = torch.stack((ids, labels, pos))
    sample = cpu[:, :MICRO]
    isolation = {}
    timers = {"sdpa": [], "varlen": []}
    check = {}
    for name in timers:
        packed = name == "varlen"
        model.set_attn_implementation(NAME if packed else "sdpa")
        isolation[name] = isolate(model, sample, packed)
        check[name] = run_batch(t1, model, sample, packed)
        if not packed:
            ref = [p.grad.cpu() for p in model.parameters()]
        else:
            check["gradient_relative_l2"] = t1.gradient_error(model, ref)
            del ref
    # One transfer, one set of plans and 32 accumulated backwards per arm.
    for order in (("sdpa", "varlen"), ("varlen", "sdpa")):
        for name in order:
            packed = name == "varlen"
            model.set_attn_implementation(NAME if packed else "sdpa")
            timers[name].append(run_batch(t1, model, cpu, packed))
            if order[0] == "sdpa":
                if not packed:
                    ref = [p.grad.cpu() for p in model.parameters()]
                else:
                    check["accumulated_gradient_relative_l2"] = t1.gradient_error(model, ref)
                    del ref
    model.set_attn_implementation("sdpa")
    seconds = {name: sum(r["seconds"] for r in series)/len(series) for name, series in timers.items()}
    return dict(groups=32, segments=sum(map(len, rows)), targets=128*2048,
                check=check, isolation=isolation, seconds=seconds,
                reduction=1 - seconds["varlen"]/seconds["sdpa"],
                max_ce_gap=max(abs(a["loss"] - b["loss"]) for a, b in zip(*timers.values())),
                max_aux_gap=max(abs(a["aux"] - b["aux"]) for a, b in zip(*timers.values())),
                trials=timers)


@torch.no_grad()
def update_error(model, start, previous):
    """L2 difference between parameter updates relative to the SDPA update."""
    moments = []
    for name, p in model.named_parameters():
        w = previous[name].to(p.device)
        base = start[name].to(p.device)
        moments.append(torch.stack(((p - w).square().sum(), (w - base).square().sum())))
    difference, reference = torch.stack(moments).sum(0).tolist()
    if not reference > 0 or not math.isfinite(reference + difference):
        raise RuntimeError("Invalid update")
    return math.sqrt(difference / reference)


def replay(t1, model, root, tokenizer, start):
    """One disposable update per backend at exactly the same committed state."""
    config = json.loads((root / "config.json").read_bytes())
    recipe, _ = t1.continuation_recipe(config, "compass", start, False)
    if recipe["router"] != "layer" or json.loads((root / "micro.json").read_bytes())["selected"] != MICRO:
        raise ValueError("Expected the four-row layer-balanced T1 primary")
    state = torch.load(t1.checkpoint(root, start), map_location="cpu", mmap=True, weights_only=True)
    if state["source_sha256"] != TRAINER or not state["next_digest"]:
        raise ValueError("Expected a committed overnight checkpoint with a next batch")
    if state["torch_version"] != str(torch.__version__):
        raise ValueError("Restore on the original training runtime")
    text = t1.Text(tokenizer)
    held, _ = t1.Stream(text, held=True).batch(0)
    if t1.digest(held.numpy().tobytes()) != state["held"]["held_sha256"]:
        raise ValueError("Different held plane")
    held = held.to("cuda", dtype=torch.int64)
    stream = t1.Stream(text, cursor=state["cursor"])
    begin = time.perf_counter()
    cpu, _ = stream.batch(start + 1)
    reader = time.perf_counter() - begin
    signature = t1.digest(cpu.numpy().tobytes())
    if signature != state["next_digest"]:
        raise ValueError("Different batch after restore")
    opt = torch.optim.AdamW(model.parameters(), lr=t1.lr(1), betas=tuple(recipe["betas"]),
                            weight_decay=recipe["weight_decay"], fused=True)
    summaries = {}
    reference = {}
    sample = next(p for p in cpu.split(MICRO, dim=1) if (p[2, :, 1:] == 0).any())
    for packed in (False, True):
        name = "varlen" if packed else "sdpa"
        model.set_attn_implementation("sdpa")
        t1.restore(root, model, opt, start, recipe=recipe)
        baseline = t1.evaluate(model, held, start)
        if (baseline["routes"] != state["held"]["routes"]
                or not math.isclose(baseline["ce"], state["held"]["ce"], abs_tol=2e-5)):
            raise RuntimeError("Restored SDPA held scores changed")
        model.set_attn_implementation(NAME if packed else "sdpa")
        # Warm the same kernels, including clipping and fused AdamW, on four
        # rows only. Discard these states and restore the committed step.
        isolation = isolate(model, sample, packed)
        run_batch(t1, model, sample, packed, opt, start + 1)
        model.zero_grad(set_to_none=True)
        cursor, _, _, expected = t1.restore(root, model, opt, start, recipe=recipe)
        if (cursor != state["cursor"] or signature != expected
                or not torch.equal(torch.get_rng_state(), state["cpu_rng"])
                or not torch.equal(torch.cuda.get_rng_state(), state["cuda_rng"])):
            raise RuntimeError("Different starting cursor or random state")
        row = run_batch(t1, model, cpu, packed, opt, start + 1)
        row["isolation"] = isolation
        if (row["targets"] != 262144 or row["lr"] != t1.lr(start + 1)
                or any(int(s["step"]) != start + 1 for s in opt.state.values())):
            raise RuntimeError("Incomplete update")
        if not packed:
            reference = {k: p.detach().cpu() for k, p in model.named_parameters()}
            gradients = [p.grad.cpu() for p in model.parameters()]
            cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
        else:
            if (not torch.equal(torch.get_rng_state(), cpu_rng)
                    or not torch.equal(torch.cuda.get_rng_state(), gpu_rng)):
                raise RuntimeError("Different post-step RNG states")
            grad_delta = t1.gradient_error(model, gradients)
            move_delta = update_error(model, state["model"], reference)
        model.zero_grad(set_to_none=True)
        model.set_attn_implementation("sdpa")
        # Ordinary SDPA evaluation and diagnostics are outside update timing.
        row["held"] = t1.evaluate(model, held, start + 1)
        summaries[name] = row
    baseline, candidate = summaries.values()
    return dict(step=start + 1, groups=32, segments=int((cpu[2] == 0).sum()),
                targets=262144, batch_sha256=signature, checkpoint=str(t1.checkpoint(root, start)),
                reader_seconds=reader, updates=summaries, identical_rng=True, warmup_rows=MICRO,
                clipped_gradient_relative_l2=grad_delta, update_relative_l2=move_delta,
                held_ce_delta=candidate["held"]["ce"] - baseline["held"]["ce"],
                loss_delta=candidate["loss"] - baseline["loss"],
                reduction=1 - candidate["seconds"] / baseline["seconds"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trainer", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    kind = parser.add_mutually_exclusive_group(required=True)
    kind.add_argument("--lengths", type=Path)
    kind.add_argument("--root", type=Path)
    parser.add_argument("--resume", type=int)
    parser.add_argument("--tokenizer", type=Path)
    args = parser.parse_args()
    if args.root and (not args.resume or not args.tokenizer):
        parser.error("Checkpoint replay needs --resume and --tokenizer")
    t1 = types.ModuleType("experiments.t1")
    raw = args.trainer.read_bytes()
    if subprocess.check_output(["zhash", "-"], input=raw).decode().split()[0] != TRAINER:
        raise ValueError("Unexpected T1 trainer")
    exec(compile(raw, "t1.py", "exec"), t1.__dict__)
    build = t1.engine(args.engine)
    register()
    torch.manual_seed(t1.SEED)
    model = build(False, "cpu", vocab_size=16384, bos_token_id=None)
    model.config.pad_token_id = 0
    if args.root:
        result = replay(t1, model.cuda(), args.root, args.tokenizer, args.resume)
    else:
        spec = json.loads(t1.checked(args.lengths, "be2f1665a43805502804baba8982c06c77b745cc6acd5050dc599410b195126e"))
        model.model.layers = model.model.layers[:2]
        model.config.num_hidden_layers = 2
        result = synthetic(t1, model.cuda(), spec["rows"])
        result.update(packing_step=spec["step"], batch_sha256=spec["batch_sha256"])
    print(json.dumps(dict(**result, device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                          transformers=transformers.__version__, layers=len(model.model.layers),
                          micro=MICRO, balance_rows=t1.MICRO, trainer=TRAINER), allow_nan=False))


if __name__ == "__main__":
    main()
