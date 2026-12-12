"""Execute one pinned L1 experiment on one or two local ranks."""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist

from .checkpoint import SingleFlight, durable
from .data import digest
from .distributed import make_reducer, ranked_step
from .architecture import CONTEXT, R1Architecture, canonical
from .model import R1
from .qat import QAT
from .recipe import L1
from .runtime import open_data, profile_updates, rank_zero_call, rng_states, stop_signals
from .train import SPEC, batch_digest, optimizers

GLOBAL_ROWS = 256
MICRO_ROWS = 128
CHECKPOINT_EVERY = 32


def emit(event, **fields):
    print(json.dumps({"event": event, **fields}), flush=True)


def load_checkpoint(run, identity, data, model, dense, sparse, rank):
    checkpoint = torch.load(run / "latest.pt", map_location="cpu", mmap=True, weights_only=True)
    progress = checkpoint["progress"]
    rows = identity["global_rows"]
    cursor, step, live, targets = progress
    if (identity != checkpoint["identity"] or not 0 <= cursor <= len(data)
            or min(step, live, targets) < 0 or targets > live or live > cursor * CONTEXT
            or len(checkpoint["rank_rng"]) != identity["world"]):
        raise ValueError("checkpoint identity or cursor differs")
    if checkpoint["next_batch"] != batch_digest(data, cursor, rows):
        raise ValueError("checkpoint next batch differs")
    model.load_state_dict(checkpoint["model"])
    dense.load_state_dict(checkpoint["dense"])
    sparse.load_state_dict(checkpoint["sparse"])
    cpu_rng, cuda_rng = checkpoint["rank_rng"][rank]
    torch.set_rng_state(cpu_rng)
    if cuda_rng is not None:
        torch.cuda.set_rng_state(cuda_rng)
    return progress


def execution(backend="torch", writer="native", bucket=25,
              checkpoint_every=CHECKPOINT_EVERY, qat="none", qat_start=0):
    """Pinned math, save policy and rollout schedule, also used by explicit forks."""
    if backend not in ("torch", "ddp", "ada", "ada-tiled") or writer not in ("native", "pinned", "sync"):
        raise ValueError("unknown execution mode")
    if bucket < 1 or checkpoint_every < 1 or qat_start < 0:
        raise ValueError("invalid execution setting")
    if qat not in ("none", "w4", "full") or (qat == "none" and qat_start):
        raise ValueError("invalid QAT schedule")
    result = {"backend": backend, "bucket_mb": bucket, "writer": writer,
              "checkpoint_every": checkpoint_every, "qat": qat, "qat_start": qat_start}
    if backend.startswith("ada"):
        from importlib.metadata import version
        result["triton"] = version("triton")
        result["bf16_reduced_precision"] = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        result["bf16_split_k"] = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k
    return result


def trajectory(args: L1) -> dict:
    """The launch limit, trace and output directory can change on resume."""
    settings = execution(args.backend, args.writer, args.bucket, args.checkpoint_every,
                         args.qat, args.qat_start)
    return {
        "execution": settings, "device": args.device,
        "spec": SPEC, "manifest": args.manifest_sha256,
        **R1Architecture(args.refinement).identity(),
        "world": args.ranks, "global_rows": args.global_rows, "micro": args.micro,
        "grouped": args.device == "cuda", "gqa": True, "seed": args.seed,
        "torch": str(torch.__version__),
        "implementation": {p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
    }


def get_writer(args, rank):
    if rank or args.writer == "sync":
        return None
    if args.writer == "pinned":
        from .pinned import PinnedSingleFlight
        return PinnedSingleFlight(args.run)
    return SingleFlight(args.run)


def run(args: L1, rank, device):
    if args.dry_run:
        raise ValueError("dry run belongs to the experiment launcher")
    if args.ranks != (dist.get_world_size() if dist.is_initialized() else 1):
        raise ValueError("unexpected local world size")
    flag = torch.zeros((), device=device, dtype=torch.int32)
    data = open_data(args, rank, flag)
    torch.manual_seed(args.seed)
    identity = trajectory(args)

    def prepare_run():
        if not args.resume:
            args.run.mkdir(parents=True, exist_ok=False)
            (args.run / "run-meta.json").write_text(json.dumps(identity, indent=2) + "\n")
            (args.run / "model.json").write_bytes(canonical(R1Architecture(args.refinement).document()) + b"\n")
        emit("initializing", pid=os.getpid(), **identity)

    rank_zero_call(prepare_run, rank, flag)
    kernel = args.backend if args.backend.startswith("ada") else "torch"
    model = R1(args.refinement, gqa=True, grouped=identity["grouped"], backend=kernel).to(device)
    quantization = QAT.mode(args.qat)
    dense, sparse, params = optimizers(model)
    cursor, step, live, supervised = (load_checkpoint(
        args.run, identity, data, model, dense, sparse, rank
    ) if args.resume else (0, 0, 0, 0))
    rows = args.global_rows
    if args.steps <= step or cursor + (args.steps - step) * rows > len(data):
        raise ValueError("pinned stream cannot supply the requested remaining updates")
    reducer = None
    if args.ranks > 1 and args.backend != "torch":
        reducer = make_reducer(model, params, args.bucket)
    writer = get_writer(args, rank)
    acknowledged = step

    def emit_committed(progress):
        nonlocal acknowledged
        if progress is not None and progress[1] > acknowledged:
            acknowledged = progress[1]
            emit("checkpoint", step=acknowledged, next_batch=batch_digest(data, progress[0], rows))

    def save():
        state = {
            "identity": identity, "model": model.state_dict(), "dense": dense.state_dict(),
            "sparse": sparse.state_dict(), "progress": (cursor, step, live, supervised),
            "next_batch": batch_digest(data, cursor, rows), "rank_rng": rank_rng,
        }
        if writer is None:
            emit_committed(durable(args.run, state))
        else:
            writer.submit(state)
            emit_committed(writer.committed)

    started_run = time.monotonic()
    prior_targets = supervised
    try:
        with stop_signals() as stop_requested, profile_updates(args, rank) as profiler:
            while step < args.steps:
                if args.writer != "sync":
                    rank_zero_call(lambda: emit_committed(writer.check()), rank, flag)
                batch = np.array(data[cursor:cursor + rows])
                batch_sha = batch_digest(batch, 0, rows) if rank == 0 else None
                model.qat = quantization if step + 1 >= args.qat_start else None
                started = time.monotonic()
                metrics = ranked_step(model, dense, sparse, params, batch, args.micro,
                                      step + 1, device, rank, args.ranks, reducer)
                if metrics is None:
                    raise ValueError("packed update has no supervised labels")
                cursor += rows
                step += 1
                live += metrics["live_inputs"]
                supervised += metrics["valid_targets"]
                if rank == 0:
                    elapsed = time.monotonic() - started
                    emit("update", step=step, **metrics, batch_sha256=batch_sha, live_total=live,
                         targets_total=supervised, seconds=elapsed,
                         targets_per_second=metrics["valid_targets"] / elapsed,
                         peak_bytes=torch.cuda.max_memory_allocated() if device.type == "cuda" else 0,
                         peak_reserved_bytes=torch.cuda.max_memory_reserved() if device.type == "cuda" else 0)
                stopping = stop_requested()
                if args.ranks > 1:
                    flag.fill_(int(stopping))
                    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
                    stopping = bool(flag.item())
                if step == 1 or step % args.checkpoint_every == 0 or step == args.steps or stopping:
                    rank_rng = rng_states(device, args.ranks)
                    rank_zero_call(save, rank, flag)
                if profiler is not None:
                    profiler.step()
                if stopping:
                    break
            if args.writer != "sync":
                rank_zero_call(lambda: emit_committed(writer.close()), rank, flag)
            if rank == 0:
                elapsed = time.monotonic() - started_run
                emit("finished", step=step, live=live, targets=supervised, stopped=stopping,
                     durable_step=acknowledged, train_and_drain_seconds=elapsed,
                     drained_targets_per_second=(supervised - prior_targets) / elapsed)
    finally:
        if writer is not None:
            writer.shutdown()


def parse_args(argv=None):
    """Keep the original direct torchrun flags and defaults for existing launchers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True, help="Absolute stopping step")
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--sync-checkpoint", action="store_true")
    parser.add_argument("--backend", choices=("torch", "ddp", "ada", "ada-tiled"), default="torch",
                        help="ada preserves the torch GEMM. ada-tiled changes FP32 reduction order.")
    parser.add_argument("--writer", choices=("native", "pinned", "sync"), default="native")
    parser.add_argument("--bucket", type=int, default=25, help="DDP bucket cap in MiB")
    parser.add_argument("--checkpoint-every", type=int, default=CHECKPOINT_EVERY)
    parser.add_argument("--qat", choices=("none", "w4", "full"), default="none")
    parser.add_argument("--qat-start", type=int, default=0, help="First absolute update with fake quantization")
    parser.add_argument("--ranks", type=int, default=2)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--global-rows", type=int, default=GLOBAL_ROWS)
    parser.add_argument("--micro", type=int, default=MICRO_ROWS)
    parser.add_argument("--refinement", type=int, default=128)
    parser.add_argument("--trace-steps", type=int, default=0)
    parser.add_argument("--trace-wait", type=int, default=3)
    options = vars(parser.parse_args(argv))
    if options.pop("sync_checkpoint"):
        if options["writer"] == "pinned":
            parser.error("the pinned writer uses single-flight saves")
        options["writer"] = "sync"
    try:
        return L1(**options)
    except ValueError as exc:
        parser.error(str(exc))


def main(argv=None):
    args = parse_args(argv)
    world = int(os.getenv("WORLD_SIZE", "1"))
    rank = int(os.getenv("LOCAL_RANK", "0"))
    if (world != args.ranks or int(os.getenv("LOCAL_WORLD_SIZE", "1")) != world
            or rank != int(os.getenv("RANK", "0")) or not 0 <= rank < world):
        raise SystemExit("expected a single host with one process per local rank")
    device = torch.device("cuda", rank) if args.device == "cuda" else torch.device("cpu")
    if args.device == "cuda":
        torch.cuda.set_device(device)
    if world == 1:
        run(args, rank, device)
        return
    cuda = device.type == "cuda"
    dist.init_process_group("nccl" if cuda else "gloo", device_id=device if cuda else None,
                            timeout=timedelta(minutes=10))
    try:
        run(args, rank, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
