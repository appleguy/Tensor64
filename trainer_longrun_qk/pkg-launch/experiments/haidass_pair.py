"""Matched Haidass learning curves on consecutive 128-update Compass batches."""
import argparse
from dataclasses import asdict
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import ModuleType

import torch


MODEL = "5f318a341bb7aa7451489488afc6ae4249b88b275cd02e2bfc4f41bf5ef1c4af"
PILOT = "7b8a17a96bcc62ccb05aa10336b441315f6741de09297201ab498508e1e58435"
SOURCE = "2eda2285b88fc873617e5ea18f75089292bb3fd0"
READS = (128, 512, 1024, 2048, 4096)
EXTENSION = (8192, 16384)
LATE = (24576, 32768)
SAVES = (1024, 2048, 4096, *EXTENSION, *LATE)


def digest(raw):
    return subprocess.check_output(["zhash", "-"], input=raw).decode().split()[0]


def module(path, name, expected):
    code = path.read_bytes()
    if digest(code) != expected:
        raise ValueError("Source changed: " + name)
    mod = ModuleType(name)
    sys.modules[name] = mod
    exec(compile(code, name + ".py", "exec"), mod.__dict__)
    return mod


def stream(raw, pilot, parent=None, *, until=16384):
    size = 3 * 128 * 2048 * 4
    if until not in (16384, 32768) or (until == 32768 and parent is None):
        raise ValueError("Unexpected stream window")
    first = (16384 if until == 32768 else 4096) if parent is not None else 0
    count = (until - first) // 128 if parent is not None else 32
    end = count * size
    tail = end + size // 4
    cursor = json.loads(raw[tail:])
    if parent is not None:
        previous = parent[f"cursor_after_{first}"]
        if cursor["start"] != previous:
            raise ValueError("Wrong source cursor")
        cursor = cursor["end"]
        if any(cursor[k][0] <= previous[k][0] for k in pilot.DOMAINS):
            raise ValueError("Source did not advance")
    if set(cursor) != set(pilot.DOMAINS) or any(len(v) != 3 or v[0] < 512 for v in cursor.values()):
        raise ValueError("Missing end cursor")
    hashes = list(parent["train"]) if parent is not None else []
    if len(hashes) != first // 128:
        raise ValueError("Unexpected completed batch count")
    hashes.extend(digest(raw[i:i+size]) for i in range(0, end, size))
    if hashes[0] != pilot.TRAIN or len(set(hashes)) != len(hashes):
        raise ValueError("Wrong first batch or repeated batch")
    pilot.check(raw[end:tail], pilot.HELD)
    # Keep each batch's three planes together when slicing the update stream.
    train = torch.frombuffer(bytearray(memoryview(raw)[:end]), dtype=torch.int32).view(count, 3, 128, 2048)
    held = torch.frombuffer(bytearray(raw[end:tail]), dtype=torch.int32).view(3, 32, 2048)
    return train, held, hashes, cursor


def models(ref, cfg, seed):
    result = {}
    for name in ("off", "on"):
        torch.manual_seed(seed)
        net = ref.RecurrentMoE(cfg, lexical_hash=True, pkm=name == "on")
        net.lexical = None  # Preserve the seeded PKM draws of both short controls.
        result[name] = net
    left = result["off"].state_dict()
    right = {k: v for k, v in result["on"].state_dict().items() if not k.startswith("pkm.")}
    if left.keys() != right.keys() or not all(torch.equal(left[k], right[k]) for k in left):
        raise ValueError("Common initial values differ")
    return result


@torch.no_grad()
def panels(pilot, net, held, top, tokens=1024):
    memory = net.pkm
    result = {}
    for length in (128, 512):
        rows = []
        hook = None
        if memory is not None:
            hook = memory.values.register_forward_pre_hook(
                lambda _, inputs: rows.append(inputs[0].detach().flatten()))
        try:
            read = pilot.evaluate(net, held, length, top, tokens)
        finally:
            if hook is not None:
                hook.remove()
        if memory is not None:
            hits = torch.bincount(torch.cat(rows), minlength=memory.values.num_embeddings)
            expected = read["targets"] * memory.heads * memory.picks
            if hits.sum().item() != expected:
                raise ValueError("Missing PKM reads")
            read["pkm"] = dict(picks=expected, unique=hits.count_nonzero().item(),
                               rows=hits.numel(), max_hits=hits.max().item())
            try:
                net.pkm = None
                read["bypass"] = pilot.evaluate(net, held, length, top, tokens)
            finally:
                net.pkm = memory
        result[str(length)] = read
    return result


def save(path, net, opt, step, identity, reports):
    state = dict(identity=identity, step=step, model=net.state_dict(), optimizer=opt.state_dict(),
                 cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state() if net.embed.weight.is_cuda else None,
                 reports=reports)
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def restore(path, net, opt, identity):
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if state["identity"] != identity or state["step"] not in SAVES:
        raise ValueError("Incompatible resume")
    net.load_state_dict(state["model"], strict=True)
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["cpu_rng"])
    if state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"])
    return state["step"], state["reports"]


def window(identity):
    return (16384, LATE) if "cursor_after_32768" in identity else (4096, EXTENSION)


def resume_arm(path, net, opt, identity, resume, parent_path):
    first, reads = window(identity)
    if resume and path.exists():
        step, reports = restore(path, net, opt, identity)
        if parent_path is not None and step not in reads:
            raise ValueError("Unexpected extension step")
        return step, reports
    if parent_path is None:
        return 0, []
    original = dict(identity, train=identity["train"][:first // 128])
    del original[f"cursor_after_{reads[-1]}"]
    step, reports = restore(parent_path, net, opt, original)
    if step != first or reports[-1]["step"] != step or not opt.state:
        raise ValueError(f"Need the completed {first} parent and optimizer")
    return step, reports


def make_optimizer(net, value_lr_scale=1):
    params = net.parameters()
    if value_lr_scale != 1:
        if value_lr_scale != 4 or net.pkm is None:
            raise ValueError("Expected the fourfold memory value rate")
        table = net.pkm.values.weight
        # Keep lr * weight_decay identical across the groups.
        params = [{"params": [p for p in params if p is not table]},
                  {"params": [table], "weight_decay": .1 / value_lr_scale}]
    opt = torch.optim.AdamW(params, lr=8e-4, betas=(.9, .95), weight_decay=.1, fused=True)
    if value_lr_scale != 1:
        def value_rate(optimizer, args, kwargs):
            # pilot.update sets every group to the current warmup rate.
            body, values = optimizer.param_groups
            values["lr"] = body["lr"] * value_lr_scale

        opt.register_step_pre_hook(value_rate)
    return opt


def arm(root, name, net, pilot, train, held, identity, resume, parent=None):
    torch.manual_seed(pilot.SEED)
    net.cuda()
    net.head.weight = net.embed.weight
    opt = make_optimizer(net, identity.get("value_lr_scale", 1))
    path = root / (name + ".pt")
    source = parent / path.name if parent is not None else None
    start, reports = resume_arm(path, net, opt, identity, resume, source)
    first, reads = window(identity) if source is not None else (0, READS)
    for stop in reads:
        if stop <= start:
            continue
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        begin = time.perf_counter()
        history = []
        for index in range(start, stop):
            batch_id, offset = divmod(index - first, 128)
            if offset == 0:
                batch = pilot.windows(train[batch_id].cuda(), 512)
            part = tuple(t[4*offset:4*offset+4] for t in batch)
            metrics = pilot.update(net, opt, part, index + 1).tolist()
            history.append(metrics)
            if len(history) == 4:
                warm = time.perf_counter()
            if offset == 127:
                print(name, index + 1, metrics, flush=True)
                del batch, part
        torch.cuda.synchronize()
        end = time.perf_counter()
        record = dict(arm=name, step=stop, start=start, seconds=end-begin,
                      steady_targets_s=(stop-start-4)*2048/(end-warm),
                      targets_s=(stop-start)*2048/(end-begin),
                      peak_allocated=torch.cuda.max_memory_allocated(),
                      peak_reserved=torch.cuda.max_memory_reserved(),
                      train_ce=sum(row[0] for row in history)/len(history),
                      parameters=sum(p.numel() for p in net.parameters()))
        if "value_lr_scale" in identity:
            body, values = opt.param_groups
            record.update(body_lr=body["lr"], value_lr=values["lr"],
                          value_weight_decay=values["weight_decay"])
        opt.zero_grad(set_to_none=True)
        record["held"] = panels(pilot, net, held, identity["config"]["top"])
        reports.append(record)
        if stop in SAVES:
            save(path, net, opt, stop, identity, reports)
        with (root / "metrics.jsonl").open("a") as log:
            print(json.dumps(record, allow_nan=False), file=log)
        print("held", name, stop, [v["ce"] for v in record["held"].values()], flush=True)
        if stop in SAVES and (root / "yield").exists():
            print("Yield at", name, stop, flush=True)
            return None
        start = stop
    return reports


def main():
    parser = argparse.ArgumentParser()
    for key in ("model", "pilot", "batches", "root"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--parent", type=Path, help="Read-only completed 4096 pair for batches 33–128")
    args = parser.parse_args()
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    if (root / "result.json").exists() or (not args.resume and any(
            (root / file).exists() for file in ("metrics.jsonl", "off.pt", "on.pt"))):
        raise FileExistsError(root)
    ref = module(args.model, "recurrent_moe", MODEL)
    pilot = module(args.pilot, "recurrent_pilot", PILOT)
    parent = None
    if args.parent is not None:
        if root.samefile(args.parent):
            raise ValueError("Use a distinct continuation root")
        parent = json.loads((args.parent / "result.json").read_text())["common"]
    train, held, hashes, cursor = stream(args.batches.read_bytes(), pilot, parent)
    cfg = ref.Config.haidass()
    common = dict(model_sha=MODEL, pilot_sha=PILOT, stream_revision=SOURCE, config=asdict(cfg),
                  seed=pilot.SEED, train=hashes, held=pilot.HELD, cursor_after_4096=cursor,
                  steps_per_batch=128, train_length=512, rows=4, micro=2, phrases=False,
                  torch=str(torch.__version__), device=torch.cuda.get_device_name(),
                  optimizer="FP32 fused AdamW .9/.95 wd .1 clip 1, linear warmup 16 to .0008",
                  precision="BF16 autocast", balance=.01)
    if parent is not None:
        common["cursor_after_4096"] = parent["cursor_after_4096"]
        common["cursor_after_16384"] = cursor
        if dict(common, train=hashes[:32], cursor_after_16384=None) != dict(parent, cursor_after_16384=None):
            raise ValueError("Changed parent configuration")
    pair = models(ref, cfg, pilot.SEED)
    held = held.cuda()
    result = dict(common=common)
    for name in ("off", "on"):
        identity = dict(common, pkm=name == "on")
        reports = arm(root, name, pair.pop(name), pilot, train, held, identity, args.resume, args.parent)
        if reports is None:
            return
        result[name] = reports
        gc.collect()
        torch.cuda.empty_cache()
    with (root / "result.json").open("x") as out:
        json.dump(result, out, allow_nan=False)


if __name__ == "__main__":
    main()
