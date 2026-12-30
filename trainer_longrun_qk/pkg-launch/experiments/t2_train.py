"""T2 packed pretraining. Compare physical batch sizes at fixed optimizer exposure."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import ModuleType
from threading import Event

import numpy as np
import torch
from torch.nn import functional as F

READER = "d5af87be88d2c4437fe55b70327e9740cf0b38af3497a3c86d0fdfe48ef00e78"
SMALL = "5fabedca391511950d9accd102f98ef37995f841f0d233c4b8c66a65b56aab7e"
LARGE = "3411e9c0cb96633ab74183a772fe48c90e1ff379d5ed4ad310529c41d9e13930"
LEXICAL = "lexical.banks.weight"
SEED = 20261229
WIDTH, ROWS = 512, 64
TARGETS = WIDTH * ROWS
SOURCES = ("fineweb", "dclm", "cosmopedia", "finephrase")
EXTRA = ((0, 2), (1, 2), (0, 1), (1, 2), (2, 3))


def source_rows(step):
    # 112/128/64/16 rows per five optimizer steps.
    extra = EXTRA[(step - 1) % 5]
    return {name: count + (i in extra)
            for i, (name, count) in enumerate(zip(SOURCES, (22, 25, 12, 3)))}


def module(path, name, expected):
    raw = path.read_bytes()
    if subprocess.check_output(["zhash", "-"], input=raw).decode().split()[0] != expected:
        raise ValueError(f"Source mismatch for {name}")
    mod = sys.modules[name] = ModuleType(name)
    exec(compile(raw, name + ".py", "exec"), mod.__dict__)
    return mod


def batch(stream, step):
    stream.rows = source_rows(step)
    return stream.batch(step)


def pack(data, micro):
    if data.shape[1] % micro:
        raise ValueError("Unequal target counts in accumulation")
    offsets, lengths = [], []
    for pos in data[2].split(micro):
        starts = np.flatnonzero(pos.numpy().reshape(-1) == 0)
        if not len(starts) or starts[0]:
            raise ValueError("Missing initial reset")
        cu = np.append(starts, pos.numel()).astype(np.int32)
        offsets.append(torch.from_numpy(cu))
        lengths.append((len(cu), int(np.diff(cu).max())))
    return data, torch.cat(offsets), lengths


def transfer(packed, device):
    data, offsets, lengths = packed
    tokens = data.to(device=device, dtype=torch.long, non_blocking=True)
    cu = offsets.to(device=device, non_blocking=True)
    return [(x.reshape(1, -1), y.flatten(), pos.reshape(1, -1), bounds, size)
            for (x, y, pos), bounds, (_, size) in zip(
                tokens.chunk(len(lengths), 1), cu.split([n for n, _ in lengths]), lengths,
                strict=True)]


def optimizer(model, fused=True, *, parent_table=None):
    decay, exempt = [], []
    for p in model.parameters():
        no_decay = p.ndim < 2 or getattr(p, "_no_weight_decay", False)
        (exempt if no_decay and p is not parent_table else decay).append(p)
    return torch.optim.AdamW([dict(params=decay, weight_decay=0.1),
                              dict(params=exempt, weight_decay=0.)],
                             lr=6e-4, betas=(0.9, 0.95), fused=fused)


def mark(events, name):
    if events is not None:
        stamp = torch.cuda.Event(enable_timing=True)
        stamp.record()
        events.append((name, stamp))


def update(model, opt, packed, step, device="cuda", events=None):
    if opt is not None:
        opt.zero_grad(set_to_none=True)
        for group in opt.param_groups:
            group["lr"] = 6e-4 * min(1., step / 128)
    mark(events, "begin")
    parts = transfer(packed, device)
    mark(events, "transfer")
    total = torch.zeros((), device=device)
    for x, y, pos, cu, size in parts:
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            h = model(x, pos, cu, size)
            loss = F.cross_entropy(F.linear(h.flatten(0, 1), model.embed.weight), y) / len(parts)
        total += loss.detach()
        mark(events, "forward_ce")
        if opt is not None:
            loss.backward()
            mark(events, "backward")
        del loss, h
    if opt is None:
        return total
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., foreach=True)
    opt.step()
    mark(events, "clip_adamw")
    return torch.stack((total, norm))


def emit(**values):
    print(json.dumps(values, allow_nan=False), flush=True)


def save_report(root, report):
    path = root / "profile.partial"
    path.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    path.replace(root / "profile.json")


def profile_arm(builder, batches, held, micro):
    torch.manual_seed(SEED)
    model = builder.build("cuda")
    opt = optimizer(model)
    count = sum(p.numel() for p in model.parameters())
    if count != builder.PARAMETERS:
        raise ValueError(count)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    history, events = [], []
    start = time.perf_counter()
    warmup = 2
    for step, data in enumerate(batches, 1):
        if step == warmup + 1:
            torch.cuda.synchronize()
            hot = time.perf_counter()
            emit(micro=micro, warm_s=hot - start)
        stamps = [] if step > warmup else None
        history.append(update(model, opt, pack(data, micro), step, events=stamps))
        if stamps:
            events.append(stamps)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - hot
    peak = torch.cuda.max_memory_allocated()
    spans = {}
    for stamps in events:
        for (_, a), (name, b) in zip(stamps, stamps[1:]):
            spans[name] = spans.get(name, 0.) + a.elapsed_time(b) / 1000
    with torch.no_grad():
        model.eval()
        held_ce = update(model, None, pack(held, 4), 0).item()
    values = torch.stack(history).cpu()
    if not torch.isfinite(values).all() or not math.isfinite(held_ce):
        raise FloatingPointError(f"Nonfinite losses or gradients at micro {micro}")
    return dict(micro=micro, parameters=count, loss_norm=values.tolist(), held_ce=held_ce,
                peak_bytes=peak, warm_s=hot - start, measured_s=elapsed, gpu_spans_s=spans,
                wall_outside_spans_s=elapsed - sum(spans.values()),
                targets_s=TARGETS * len(events) / elapsed)


def profile(args, reader, text, builder):
    start = time.perf_counter()
    stream = reader.Stream(text)
    batches = [batch(stream, i)[0] for i in range(1, 7)]
    held = reader.Stream(text, held=True).batch(0)[0]
    report = dict(reader=READER, model=args.model_pin, seed=SEED, stage_s=time.perf_counter()-start,
                  revision=os.getenv("T2_REVISION"), source=os.getenv("T2_SOURCE_SHA"),
                  batches=[reader.batch_digest(b) for b in batches], held=reader.batch_digest(held),
                  targets_per_update=TARGETS, measured_updates=4, arms=[])
    emit(**report)
    if args.preflight:
        for micro in args.micro:
            transfer(pack(batches[0], micro), "cpu")
        return
    args.root.mkdir(exist_ok=True, parents=True)
    for micro in args.micro:
        emit(start_micro=micro)
        try:
            arm = profile_arm(builder, batches, held, micro)
        except torch.cuda.OutOfMemoryError:
            arm = dict(micro=micro, oom=True)
        report["arms"].append(arm)
        emit(**arm)
        save_report(args.root, report)
        gc.collect()
        torch.cuda.empty_cache()
        if arm.get("oom"):
            break
    if not any("targets_s" in arm for arm in report["arms"]):
        raise RuntimeError("No profile arm completed")


def checkpoint(root, state):
    # One rolling save. A regular milestone stays in place via a relative link.
    scratch = root / "saving.partial"
    latest = root / "latest.pt"
    torch.save(state, scratch)
    if state["step"] % 4096 == 0:
        milestone = root / f"step-{state['step']:08d}.pt"
        scratch.replace(milestone)
        scratch = root / "link.partial"
        if scratch.is_symlink():
            scratch.unlink()
        scratch.symlink_to(milestone.name)
    scratch.replace(latest)


def widen_table(value):
    # Bank b, address h: the old row is b * 2**17 + (h & (2**17 - 1)).
    return value.view(4, -1, value.size(1)).repeat(1, 8, 1).flatten(0, 1)


def widen_state(state, model, opt):
    weights = state["model"]
    table = dict(model.named_parameters())[LEXICAL]
    old = weights[LEXICAL]
    if table.shape != (old.size(0) * 8, old.size(1)):
        raise ValueError("Expected exactly eight times the original rows")
    # Recover original parameter IDs before moving the table into the exempt group.
    # PyTorch pairs parameters by group position, not by name.
    saved = state["opt"]
    parent = optimizer(model, fused=False, parent_table=table)
    index = {}
    for group, stored in zip(parent.param_groups, saved["param_groups"], strict=True):
        if group["weight_decay"] != stored["weight_decay"]:
            raise ValueError("Parent optimizer group mismatch")
        index.update(zip(group["params"], stored["params"], strict=True))
    for group, stored in zip(opt.param_groups, saved["param_groups"], strict=True):
        stored["params"] = [index[p] for p in group["params"]]
    moments = saved["state"][index[table]]
    weights[LEXICAL] = widen_table(old)
    for key in ("exp_avg", "exp_avg_sq"):
        if moments[key].shape != old.shape:
            raise ValueError("Wrong lexical moment shape")
        moments[key] = widen_table(moments[key])


def restore(root, recipe, model, opt, device, expand_from=None):
    path = root / "latest.pt"
    fresh = not path.exists() and not path.is_symlink()
    if fresh and expand_from is None:
        return 0, None, None
    state = torch.load(expand_from if fresh else path, weights_only=True, map_location="cpu")
    if fresh:
        expected = dict(recipe, name="t2.hybrid.base", model=SMALL, parameters=100_392_800, micro=32)
        if (state["recipe"] != expected or state["step"] != 4096 or
                recipe["model"] != LARGE or not state["next_digest"]):
            raise ValueError("Wrong T2 expansion parent or child")
        widen_state(state, model, opt)
        emit(expanded_from=str(expand_from), parent_revision=state["revision"],
             parent_held_ce=state["held_ce"], parent_step=state["step"])
    elif state["recipe"] != recipe:
        raise ValueError("Saved T2 recipe differs")
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["opt"])
    torch.set_rng_state(state["rng"])
    if device == "cuda":
        torch.cuda.set_rng_state(state["cuda_rng"])
    return state["step"], state["cursor"], state["next_digest"]


def train(args, reader, text, builder, device="cuda", stop=None):
    micro, = args.micro
    if micro < 1 or ROWS % micro or args.until is None or args.until <= 0:
        raise ValueError("Use a divisor of 64 and a positive absolute --until step")
    args.root.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(SEED)
    model = builder.build(device)
    opt = optimizer(model, fused=device == "cuda")
    held = reader.Stream(text, held=True).batch(0)[0]
    validation_batch = pack(held, min(32, micro))
    recipe = dict(name="t2.hybrid.base", seed=SEED, reader=READER, model=args.model_pin,
                  held=reader.batch_digest(held), targets=TARGETS, length=WIDTH, micro=micro,
                  mix=[source_rows(i) for i in range(1, 6)], warmup=128, peak=6e-4,
                  betas=[0.9, 0.95], clip=1., decay=0.1, parameters=builder.PARAMETERS)
    origin = dict(revision=os.getenv("T2_REVISION"), source=os.getenv("T2_SOURCE_SHA"))
    parent = getattr(args, "expand_from", None)
    if args.model_pin == LARGE:
        recipe["name"] = "t2.hybrid.lex8x"
        if parent is None and not (args.root / "latest.pt").exists():
            raise ValueError("Specify --expand-from for the initial XL segment")
        origin.update(parent_model=SMALL, parent_step=4096)
    first, cursor, expected = restore(args.root, recipe, model, opt, device, parent)
    if first == 4096 and parent is not None:
        with torch.no_grad():
            model.eval()
            emit(expanded_held_ce=update(model, None, validation_batch, 0, device).item())
            model.train()
    emit(resumed=first, until=args.until, recipe=recipe, **origin)
    if first >= args.until:
        return
    stream = reader.Stream(text, cursor=cursor)
    current = batch(stream, first + 1)
    initial = reader.batch_digest(current[0])
    if expected is not None and initial != expected:
        raise ValueError("Restart batch disagrees with checkpoint")
    emit(first_step=first + 1, digest=initial)
    clock = time.perf_counter
    start = window = clock()
    history = []
    wait = total_wait = saving = validation = 0.
    with ThreadPoolExecutor(max_workers=1) as pool:
        for step in range(first + 1, args.until + 1):
            data, consumed = current
            future = pool.submit(batch, stream, step + 1) if step < args.until else None
            history.append(update(model, opt, pack(data, micro), step, device))
            # A failed lookahead must never discard a completed finite-source update.
            stamp = clock()
            failure = future.exception() if future else None
            current = future.result() if future and failure is None else None
            blocked = clock() - stamp
            wait += blocked
            total_wait += blocked
            interrupted = stop is not None and stop.is_set()
            save = step % 256 == 0 or current is None or interrupted
            if save or step % 32 == 0 or step == first + 1:
                values = torch.stack(history).cpu()
                if not torch.isfinite(values).all():
                    raise FloatingPointError(f"Nonfinite training loss or gradient through {step}")
                end = clock()
                emit(step=step, targets=step * TARGETS, lr=opt.param_groups[0]["lr"],
                     train_ce=values[:, 0].mean().item(), grad_max=values[:, 1].max().item(),
                     steps=len(history), wall_s=end-window, input_wait_s=wait,
                     targets_s=len(history)*TARGETS/(end-window))
                history.clear()
                window, wait = end, 0.
            if save:
                stamp = clock()
                opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    model.eval()
                    held_ce = update(model, None, validation_batch, 0, device).item()
                    model.train()
                if not math.isfinite(held_ce):
                    raise FloatingPointError(f"Nonfinite held CE at {step}")
                validation += clock() - stamp
                stamp = clock()
                digest = reader.batch_digest(current[0]) if current is not None else None
                checkpoint(args.root, dict(step=step, recipe=recipe, cursor=consumed,
                           model=model.state_dict(), opt=opt.state_dict(), next_digest=digest,
                           held_ce=held_ce, rng=torch.get_rng_state(),
                           cuda_rng=torch.cuda.get_rng_state() if device == "cuda" else None,
                           **origin))
                saving += clock() - stamp
                elapsed = clock() - start
                emit(saved=step, held_ce=held_ce, next_digest=digest, cursor=consumed,
                     elapsed_s=elapsed, validation_s=validation, save_s=saving,
                     peak_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None,
                     input_wait_total_s=total_wait, net_targets_s=(step-first)*TARGETS/elapsed)
                window, wait = clock(), 0.
                if failure is not None:
                    raise failure
                if interrupted:
                    raise SystemExit(143)


def main():
    parser = argparse.ArgumentParser()
    for arg in ("reader", "model", "tokenizer", "root"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--model-pin", required=True)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--profile", action="store_true")
    modes.add_argument("--train", action="store_true")
    parser.add_argument("--until", type=int)
    parser.add_argument("--expand-from", type=Path)
    parser.add_argument("--micro", nargs="+", type=int, default=[4, 16, 32, 64])
    args = parser.parse_args()
    reader = module(args.reader, "t2_reader", READER)
    reader.LENGTH = WIDTH
    reader.POSITIONS = np.arange(WIDTH, dtype=np.int32)
    builder = module(args.model, "t2_model", args.model_pin)
    text = reader.Text(args.tokenizer)
    if args.train:
        stop = Event()
        signal.signal(signal.SIGTERM, lambda *_: stop.set())
        train(args, reader, text, builder, stop=stop)
    else:
        profile(args, reader, text, builder)


if __name__ == "__main__":
    main()

# tensor64-training-lead-2 · Codex GPT-6 · 01a2c2f8-269f-7f31-be0d-9bfe3b3ee649 · trial-dlq.12.53.3
