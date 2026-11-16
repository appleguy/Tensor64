"""Training, compression, and evaluation of the from-scratch models."""

import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from .models import build_model, recipe, tables
from .quantization import LowBitForward, compress, decompress, table_bytes


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def parse_bits(text, orders=2):
    bits = [int(b) for b in str(text).replace("/", ",").split(",")]
    if len(bits) == 1:
        bits *= orders
    if len(bits) != orders or any(b not in (*range(1, 9), 16) for b in bits):
        raise ValueError(
            f"Provide one precision or {orders} comma-separated precisions."
        )
    return bits


def autocast(device):
    return (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if str(device).startswith("cuda")
        else torch.autocast("cpu", dtype=torch.bfloat16)
    )


def load(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ck["config"]
    model = build_model(cfg["model"], cfg["rows"], cfg["seed"])
    model.load_state_dict(ck["model"])
    return model.to(device), cfg


@torch.no_grad()
def score(model, data_dir, split="validation", batch_size=8, device="cuda", limit=None):
    data_dir = Path(data_dir)
    data = np.load(data_dir / f"{split}.npy", mmap_mode="r")
    token_bytes = torch.load(
        data_dir / "tokenizer/token_bytes.pt", map_location=device, weights_only=True
    )
    stop = len(data) if limit is None else min(limit, len(data))
    if stop <= 0:
        raise ValueError("Evaluation requires at least one sequence.")
    model.eval()
    nats = byte_count = normal = all_nats = 0.0
    with autocast(device):
        for start in range(0, stop, batch_size):
            d = torch.from_numpy(
                np.array(data[start : min(stop, start + batch_size)], dtype=np.int64)
            ).to(device)
            x, y = d[:, :-1].contiguous(), d[:, 1:].contiguous()
            loss = model(x, y, reduction="none").reshape_as(y).double()
            lengths = token_bytes[y]
            mask = lengths > 0
            nats += (loss * mask).sum().item()
            byte_count += lengths.sum().item()
            normal += mask.sum().item()
            all_nats += loss.sum().item()
    return dict(
        bpb=nats / (math.log(2) * byte_count),
        perplexity=math.exp(nats / normal),
        cross_entropy=all_nats / (stop * (data.shape[1] - 1)),
        target_tokens=stop * (data.shape[1] - 1),
    )


def train(args, finetune=False):
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "model.pt").exists():
        raise ValueError("Output already contains model.pt. Choose a new directory.")
    if finetune:
        model, source = load(args.checkpoint, args.device)
        name, rows, seed = source["model"], source["rows"], source["seed"]
    else:
        name, rows, seed = args.model, args.rows, args.seed
        model = build_model(name, rows, seed, device=args.device)
    torch.manual_seed(seed)
    cfg = recipe(name, finetune)
    for key in ("updates", "microbatch", "batch_rows", "first_row", "lr_factor"):
        if getattr(args, key, None) is not None:
            cfg[key] = getattr(args, key)
    cfg.update(
        model=name,
        rows=rows,
        seed=seed,
        bits=parse_bits(args.bits),
        codebook=args.codebook,
        scale=args.scale,
        finetune=finetune,
    )
    if cfg["batch_rows"] % cfg["microbatch"]:
        raise ValueError("Microbatch must divide the number of sequences per update.")
    if min(cfg["updates"], cfg["microbatch"]) < 1 or cfg["first_row"] < 0:
        raise ValueError(
            "Updates and microbatch must be positive; first-row must be nonnegative."
        )
    cache = np.load(Path(args.data) / "train.npy", mmap_mode="r")
    end = cfg["first_row"] + cfg["updates"] * cfg["batch_rows"]
    if end > len(cache):
        raise ValueError(
            f"Training needs {end:,} packed sequences but the data has {len(cache):,}."
        )
    tab = list(tables(model))
    tids = {id(p) for t in tab for p in t.parameters()}
    backbone = [p for p in model.parameters() if id(p) not in tids]
    table_parameters = [t.weight for t in tab]
    is_nano = name.startswith("nanochat")
    if is_nano:
        opts = [
            model.setup_optimizer(
                unembedding_lr=0.004,
                embedding_lr=0.6,
                matrix_lr=0.04,
                scalar_lr=0.5,
                weight_decay=0.2,
                adam_betas=(0.8, 0.95),
            )
        ]
    else:
        fused = str(args.device).startswith("cuda")
        opts = [
            torch.optim.AdamW(
                [
                    {
                        "params": [p for p in backbone if p.ndim >= 2],
                        "weight_decay": 0.1,
                    },
                    {
                        "params": [p for p in backbone if p.ndim < 2],
                        "weight_decay": 0.0,
                    },
                ],
                lr=cfg["backbone_lr"],
                betas=(0.9, 0.95),
                eps=1e-8,
                fused=fused,
            )
        ]
        if tab:
            opts.append(
                torch.optim.AdamW(
                    table_parameters,
                    lr=cfg["table_lr"],
                    betas=(0.8, 0.95),
                    eps=1e-8,
                    weight_decay=0.0,
                    fused=fused,
                )
            )
    rates = [[g["lr"] for g in opt.param_groups] for opt in opts]
    hooks = [
        LowBitForward(t, cfg["bits"][i // 2], args.codebook, args.scale)
        for i, t in enumerate(tab)
        if cfg["bits"][i // 2] != 16
    ]
    compiled = torch.compile(model, dynamic=False) if args.compile else model
    save_json(output / "config.json", cfg)
    accum = cfg["batch_rows"] // cfg["microbatch"]
    start_time = time.time()
    with (output / "training.jsonl").open("w") as log:
        for step in range(cfg["updates"]):
            model.train()
            progress = min(max(step - 11, 0) / max(1, cfg["updates"] - 11), 1.0)
            if finetune:
                factor = cfg["lr_factor"] * min(1.0, (step + 1) / cfg["warmup"])
            elif is_nano:
                factor = 1.0 if progress < 0.5 else 2 * (1 - progress)
            else:
                warm = cfg["warmup"]
                factor = (
                    (step + 1) / warm
                    if step < warm
                    else 0.1
                    + 0.9
                    * 0.5
                    * (
                        1
                        + math.cos(
                            math.pi * (step - warm) / max(1, cfg["updates"] - warm - 1)
                        )
                    )
                )
            for opt, lrs in zip(opts, rates):
                for group, lr in zip(opt.param_groups, lrs):
                    group["lr"] = lr * factor
                    if is_nano and not finetune and group.get("kind") == "muon":
                        group["momentum"] = 0.85 + min(step / 300, 1.0) * 0.1
                        group["weight_decay"] = 0.2 * (1 - progress)
                opt.zero_grad(set_to_none=True)
            if step < 100 or step % 25 == 0:
                for hook in hooks:
                    hook.refit()
            total = 0.0
            for j in range(accum):
                first = (
                    cfg["first_row"] + step * cfg["batch_rows"] + j * cfg["microbatch"]
                )
                d = torch.from_numpy(
                    np.array(cache[first : first + cfg["microbatch"]], dtype=np.int64)
                ).to(args.device)
                with autocast(args.device):
                    loss = compiled(d[:, :-1].contiguous(), d[:, 1:].contiguous())
                (loss / accum).backward()
                total += loss.detach().item() / accum
            if not math.isfinite(total):
                raise FloatingPointError(f"Non-finite loss at update {step + 1}")
            if not is_nano or finetune:
                torch.nn.utils.clip_grad_norm_(backbone, 1.0, error_if_nonfinite=True)
                if table_parameters:
                    torch.nn.utils.clip_grad_norm_(
                        table_parameters, 1.0, error_if_nonfinite=True
                    )
            for opt in opts:
                opt.step()
            row = dict(update=step + 1, loss=total, lr_multiplier=factor)
            log.write(json.dumps(row) + "\n")
            if step % 20 == 0 or step + 1 == cfg["updates"]:
                log.flush()
                print(
                    f"Update {step + 1}/{cfg['updates']}: loss {total:.4f}", flush=True
                )
    for hook in hooks:
        hook.remove()
    torch.save(
        {
            "config": cfg,
            "model": {n: p.detach().cpu() for n, p in model.state_dict().items()},
        },
        output / "model.pt",
    )
    save_json(
        output / "training.json",
        dict(
            updates=cfg["updates"],
            targets=cfg["updates"] * cfg["batch_rows"] * (cache.shape[1] - 1),
            seconds=time.time() - start_time,
        ),
    )
    print(f"Saved {output / 'model.pt'}")


def evaluate(args):
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    model, cfg = load(args.checkpoint, args.device)
    bits = parse_bits(args.bits)
    storage = 0
    original = 0
    packed = {}
    with torch.no_grad():
        for i, t in enumerate(tables(model)):
            b = bits[i // 2]
            original += t.weight.numel() * 2
            if b != 16:
                p = compress(t.weight.detach(), b, args.codebook, args.scale)
                t.weight.copy_(decompress(p, args.device))
                storage += table_bytes(*t.weight.shape, b, len(p["codebook"]))
                if args.export:
                    packed[str(i)] = p
            else:
                storage += t.weight.numel() * 2
                if args.export:
                    packed[str(i)] = {"bits": 16, "weight": t.weight.detach().cpu()}
    if args.export:
        export = Path(args.export)
        export.parent.mkdir(parents=True, exist_ok=True)
        torch.save(packed, export)
    fwd = torch.compile(model, dynamic=False) if args.compile else model
    result = score(fwd, args.data, args.split, args.microbatch, args.device, args.limit)
    result.update(
        model=cfg["model"],
        seed=cfg["seed"],
        rows=cfg["rows"],
        bits=bits,
        codebook=args.codebook,
        scale=args.scale,
        table_bytes=storage,
        table_memory_saved_percent=100 * (1 - storage / original) if original else 0.0,
    )
    save_json(args.output, result)
    print(json.dumps(result, indent=2))


def compare(args):
    dense, original, compressed = [
        json.loads(Path(p).read_text())
        for p in (args.no_table, args.reference, args.compressed)
    ]
    gain = dense["bpb"] - original["bpb"]
    if gain <= 0:
        raise ValueError(
            "The reference tables did not improve on the model without tables."
        )
    result = dict(
        bpb=compressed["bpb"],
        improvement_percent=100 * (dense["bpb"] - compressed["bpb"]) / gain,
        loss_change_percent=100 * (compressed["bpb"] / original["bpb"] - 1),
        table_memory_saved_percent=100
        * (1 - compressed["table_bytes"] / original["table_bytes"]),
    )
    print(json.dumps(result, indent=2))
