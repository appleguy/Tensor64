"""Short paired attention experiment with resident Compass rows and no model export."""
import argparse
from dataclasses import asdict
import gc
import json
from pathlib import Path
import subprocess
import sys
import time
from types import ModuleType

import torch
from torch.nn import functional as F


TRAIN = "e92994d94ef711148ae8fe190cd83a3b6abc68ccf0185e8282c61650b5d89f3b"
HELD = "2e8cfaf7ea49edbed53fbd189ee7651999b1cbf70807834bca1867f04332f3d2"
DOMAINS = ("fineweb", "dclm", "cosmopedia", "finephrase")
SEED = 181218


def check(raw, expected):
    if subprocess.check_output(["zhash", "-"], input=raw).decode().split()[0] != expected:
        raise ValueError("Unexpected stream digest")


def batches(raw):
    size = 3 * 2048 * 4
    if len(raw) != 160 * size:
        raise ValueError("Expected one complete train and one held batch")
    train, held = raw[:128 * size], raw[128 * size:]
    check(train, TRAIN)
    check(held, HELD)
    return tuple(torch.frombuffer(bytearray(part), dtype=torch.int32).reshape(3, -1, 2048)
                 for part in (train, held))


def windows(batch, length):
    # Keep the original same-document lookahead or EOS label at every cut.
    if batch.shape[0] != 3 or batch.shape[-1] % length:
        raise ValueError("Incomplete window")
    x, y, position = batch.reshape(3, -1, length).long()
    reset = position.eq(0)
    reset[:, 0] = True
    return x, y, reset


def pair(ref, configs, pkm=True, phrases=True):
    models = []
    for cfg in configs:
        torch.manual_seed(SEED)
        # PKM is initialized after the phrase tables. Keep its original RNG draws.
        model = ref.RecurrentMoE(cfg, lexical_hash=True, pkm=pkm)
        if not phrases:
            model.lexical = None
        models.append(model)
    a, b = models
    left = dict(a.named_parameters())
    right = dict(b.named_parameters())
    shared, distinct = 0, []
    with torch.no_grad():
        for name in sorted(left.keys() | right.keys()):
            if name not in left or name not in right or left[name].shape != right[name].shape:
                if ".attn." not in name:
                    raise ValueError(f"Unmatched body parameter {name}")
                distinct.append(name)
                continue
            right[name].copy_(left[name])
            shared += left[name].numel()
    if any(net.head.weight is not net.embed.weight for net in models):
        raise ValueError("Expected a single tied table")
    return models, shared, distinct


def loss(model, batch):
    x, y, reset = batch
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        logits, aux, _ = model(x, reset)
        ce = F.cross_entropy(logits.flatten(0, 1), y.flatten())
    return ce, aux


@torch.no_grad()
def evaluate(model, held, length, top, tokens=1024):
    """Equal domains, all targets, counts from actual expert dispatches."""
    model.eval()
    x, y, reset = windows(held, length)
    loads = [[0] * len(b.experts) for b in model.core for _ in range(2)]
    handles = []
    for i, block in enumerate(model.core):
        visit = [0]

        def start(_, inputs, counter=visit):
            counter[0] += 1

        block_handle = block.register_forward_pre_hook(start)
        handles.append(block_handle)
        for j, expert in enumerate(block.experts):
            def count(_, inputs, block_id=i, expert_id=j, counter=visit):
                k = (counter[0] - 1) % 2 * len(model.core) + block_id
                loads[k][expert_id] += inputs[0].shape[0]

            handles.append(expert.register_forward_pre_hook(count))
    try:
        rows = tokens // length
        if not rows or x.shape[0] % (rows * len(DOMAINS)):
            raise ValueError("Domain counts must align to whole evaluations")
        ce = [loss(model, (u, v, z))[0] for u, v, z in
              zip(x.split(rows), y.split(rows), reset.split(rows), strict=True)]
    finally:
        for hook in handles:
            hook.remove()
        model.train()
    by_domain = torch.stack(ce).reshape(len(DOMAINS), -1).mean(1)
    if any(sum(layer) != top * x.numel() for layer in loads):
        raise RuntimeError("Incomplete route counts")
    return dict(context=length, targets=x.numel(), ce=by_domain.mean().item(),
                by_domain=dict(zip(DOMAINS, by_domain.tolist())), routes=loads,
                active=sum(n > 0 for layer in loads for n in layer),
                min_hits=min(map(min, loads)), max_hits=max(map(max, loads)))


def update(model, optimizer, batch, step):
    # A short local schedule shared by both arms.
    if any(t.shape[0] != 4 for t in batch):
        raise ValueError("Expected four rows per update")
    lr = 0.0008 * min(1., step / 16)
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    terms = []
    for part in zip(*(column.split(2) for column in batch), strict=True):
        ce, aux = loss(model, part)
        ((ce + 0.01 * aux) / 2).backward()
        terms.append(torch.stack((ce.detach(), aux.detach())))
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    return torch.cat((torch.stack(terms).mean(0), norm.reshape(1)))


def run(model, config, train, held):
    torch.manual_seed(SEED)
    model.cuda()
    model.head.weight = model.embed.weight
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, betas=(.9, .95), weight_decay=.1, fused=True)
    x, y, reset = windows(train, 512)
    if x.shape[0] != 512:
        raise ValueError("Expected 128 updates")
    initial = evaluate(model, held, 128, config.top)
    history = []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for i in range(128):
        batch = tuple(col[4*i:4*i+4] for col in (x, y, reset))
        metrics = update(model, opt, batch, i+1).tolist()
        history.append(metrics)
        if i == 3:
            warm = time.perf_counter()
        if i in (3, 31, 63, 95, 127):
            print(f"step {i+1} ce/aux/norm {metrics}", flush=True)
    end = time.perf_counter()
    peak = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    opt.zero_grad(set_to_none=True)
    final = [evaluate(model, held, n, config.top) for n in (128, 512)]
    return dict(config=asdict(config), parameters=sum(p.numel() for p in model.parameters()),
                initial=initial, final=final, ce_aux_norm=history, seconds=end-start,
                steady_seconds=end-warm, steady_targets_s=124*2048/(end-warm),
                peak_allocated=peak, peak_reserved=reserved)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-sha", required=True)
    parser.add_argument("--batches", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-pkm", action="store_true")
    parser.add_argument("--no-phrases", action="store_true")
    args = parser.parse_args()
    code = args.model.read_bytes()
    check(code, args.model_sha)
    ref = ModuleType("recurrent_moe")
    sys.modules[ref.__name__] = ref
    exec(compile(code, "recurrent_moe.py", "exec"), ref.__dict__)
    if args.output.exists():
        raise FileExistsError(args.output)
    train, held = batches(args.batches.read_bytes())
    configs = [ref.Config.haidass(), ref.Config.v6()]
    models, shared, distinct = pair(ref, configs, pkm=not args.no_pkm, phrases=not args.no_phrases)
    train, held = train.cuda(), held.cuda()
    result = dict(seed=SEED, device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  source=args.model_sha, train=TRAIN, held=HELD, pkm=not args.no_pkm,
                  phrases=not args.no_phrases, matched_parameters=shared, differing_tensors=distinct,
                  optimizer="FP32 fused AdamW .9/.95 wd .1 clip 1, linear warmup 16 to .0008",
                  precision="BF16 autocast", balance=.01, rows=4, micro=2, length=512, updates=128)
    for name, cfg in zip(("haidass", "v6"), configs, strict=True):
        print(f"Starting {name}", flush=True)
        result[name] = run(models.pop(0), cfg, train, held)
        gc.collect()
        torch.cuda.empty_cache()
    with args.output.open("x") as f:
        json.dump(result, f, allow_nan=False)


if __name__ == "__main__":
    main()
