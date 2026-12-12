"""Local execution services shared by the one- and two-rank L1 workers."""
from contextlib import contextmanager
from datetime import datetime
import hashlib
import json
import os
import signal

import numpy as np
import torch
import torch.distributed as dist

from .data import TOKENIZER_SHA, digest
from .model import CONTEXT


def rank_zero_call(operation, rank, flag):
    """Make writer failures visible before any rank enters the next backward."""
    if not dist.is_initialized():
        if rank != 0:
            raise ValueError("a local run requires rank zero")
        operation()
        return
    failure = None
    flag.zero_()
    if rank == 0:
        try:
            operation()
        except Exception as exc:
            failure = exc
            flag.fill_(1)
    dist.broadcast(flag, 0)
    if flag.item():
        raise RuntimeError("rank-zero operation failed") from failure


def file_identity(path):
    stat = path.stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def open_data(args, rank, flag):
    """Read the pinned corpus once per node, with an independent mmap per rank.

    All local workers must map the same unmodified inode. Hold the shared
    file contract for the run. Resume verifies the next global batch too.
    """
    raw = (args.data / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    if hashlib.sha256(raw).hexdigest() != args.manifest_sha256 or manifest["tokenizer_sha256"] != TOKENIZER_SHA:
        raise ValueError("manifest or tokenizer differs from the launch pin")
    train = args.data / "train.npy"
    before = file_identity(train)
    data = np.load(train, mmap_mode="r", allow_pickle=False)
    if data.shape != (manifest["train"]["rows"], 5, CONTEXT) or data.dtype.kind != "i":
        raise ValueError("invalid packed train geometry or dtype")
    if args.ranks > 1:
        identities = [None] * args.ranks
        dist.all_gather_object(identities, (before, args.manifest_sha256))
        if any(identity != identities[0] for identity in identities):
            raise ValueError("ranks mapped different training data")

    def verify():
        if digest(train) != manifest["train"]["sha256"]:
            raise ValueError("training data differs from manifest")

    rank_zero_call(verify, rank, flag)
    if before != file_identity(train):
        raise ValueError("training data changed during verification")
    return data


def rng_states(device, world):
    local = torch.get_rng_state(), torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    if world == 1:
        return [local]
    states = [None] * world
    dist.all_gather_object(states, local)
    return states


@contextmanager
def stop_signals():
    """Request a coordinated save at a step boundary. Restore handlers on exit."""
    stopping = False

    def request(*_):
        nonlocal stopping
        stopping = True

    saved = {s: signal.signal(s, request) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        yield lambda: stopping
    finally:
        for s, handler in saved.items():
            signal.signal(s, handler)


@contextmanager
def profile_updates(args, rank):
    """One bounded native PyTorch Profiler trace per worker, off by default."""
    if not args.trace_steps:
        yield None
        return
    from torch.profiler import ProfilerActivity, profile, schedule
    activities = [ProfilerActivity.CPU]
    if args.device == "cuda":
        activities.append(ProfilerActivity.CUDA)
    label = f"profile-rank{rank}-{os.getpid()}-{datetime.now():%Y%m%d-%H%M%S}"

    def write(prof):
        prof.export_chrome_trace(str(args.run / f"{label}.json.gz"))
        rows = [dict(op=e.key, calls=e.count, cpu_us=e.self_cpu_time_total,
                     device_us=e.self_device_time_total) for e in prof.key_averages()]
        (args.run / f"{label}-ops.json").write_text(json.dumps(rows, indent=2) + "\n")

    with profile(activities=activities, on_trace_ready=write,
                 schedule=schedule(wait=args.trace_wait, warmup=1,
                                   active=args.trace_steps, repeat=1)) as prof:
        yield prof

