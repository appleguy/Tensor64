"""Train the F128 L1 parent on two local CUDA ranks."""
import argparse
import json
import os
import signal
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from .checkpoint import SingleFlight, durable
from .data import TOKENIZER_SHA, digest
from .distributed import make_reducer, ranked_step
from .qat import QAT
from .model import CONTEXT, HASH_SALTS, R1
from .train import SPEC, batch_digest, optimizers

GLOBAL_ROWS = 256
MICRO_ROWS = 128
CHECKPOINT_EVERY = 32


def emit(event, **fields):
    print(json.dumps({"event": event, **fields}), flush=True)


def rank_zero_call(operation, rank, flag):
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
        raise RuntimeError("rank-zero checkpoint or run setup failed") from failure


def load_checkpoint(run, identity, data, model, dense, sparse, rank):
    checkpoint = torch.load(run / "latest.pt", map_location="cpu",
                            mmap=True, weights_only=True)
    progress = checkpoint["progress"]
    if identity != checkpoint["identity"] or progress[0] > len(data):
        raise ValueError("checkpoint identity or cursor differs")
    if checkpoint["next_batch"] != batch_digest(data, progress[0]):
        raise ValueError("checkpoint next batch differs")
    model.load_state_dict(checkpoint["model"])
    dense.load_state_dict(checkpoint["dense"])
    sparse.load_state_dict(checkpoint["sparse"])
    cpu_rng, cuda_rng = checkpoint["rank_rng"][rank]
    torch.set_rng_state(cpu_rng)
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


def run(args, rank, device):
    manifest_path = args.data / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    if digest(manifest_path) != args.manifest_sha256 or manifest["tokenizer_sha256"] != TOKENIZER_SHA:
        raise ValueError("manifest or tokenizer differs from the launch pin")
    train_path = args.data / "train.npy"
    if digest(train_path) != manifest["train"]["sha256"]:
        raise ValueError("training data differs from manifest")
    data = np.load(train_path, mmap_mode="r", allow_pickle=False)
    if data.shape != (manifest["train"]["rows"], 5, CONTEXT) or data.dtype.kind != "i":
        raise ValueError("invalid packed train geometry or dtype")

    torch.manual_seed(args.seed)
    settings = execution(args.backend, "sync" if args.sync_checkpoint else args.writer, args.bucket,
                         args.checkpoint_every, args.qat, args.qat_start)
    identity = {
        "execution": settings,
        "spec": SPEC, "manifest": args.manifest_sha256, "ctx": CONTEXT,
        "passes": 3, "reads": 21, "slots": 18, "refinement": 128,
        "world": 2, "global_rows": GLOBAL_ROWS, "micro": MICRO_ROWS,
        "grouped": True, "gqa": True, "seed": args.seed, "salts": HASH_SALTS,
        "torch": str(torch.__version__),
        "implementation": {p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
    }
    flag = torch.zeros((), device=device, dtype=torch.int32)

    def prepare_run():
        if not args.resume:
            args.run.mkdir(parents=True, exist_ok=False)
            (args.run / "run-meta.json").write_text(json.dumps(identity, indent=2) + "\n")
        emit("initializing", pid=os.getpid(), **identity)

    rank_zero_call(prepare_run, rank, flag)
    kernel = args.backend if args.backend.startswith("ada") else "torch"
    model = R1(gqa=True, grouped=True, backend=kernel).to(device)
    quantization = QAT.mode(args.qat)
    dense, sparse, params = optimizers(model)
    cursor, step, live, supervised = (load_checkpoint(
        args.run, identity, data, model, dense, sparse, rank
    ) if args.resume else (0, 0, 0, 0))
    if args.steps <= step or cursor + (args.steps - step) * GLOBAL_ROWS > len(data):
        raise ValueError("pinned stream cannot supply the requested remaining updates")

    reducer = make_reducer(model, params, args.bucket) if args.backend != "torch" else None
    stop_requested = False

    def request_stop(*_):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    writer = None
    if rank == 0 and not args.sync_checkpoint:
        if args.writer == "pinned":
            from .pinned import PinnedSingleFlight
            writer = PinnedSingleFlight(args.run)
        else:
            writer = SingleFlight(args.run)
    acknowledged = step

    def emit_committed(progress):
        nonlocal acknowledged
        if progress is not None and progress[1] > acknowledged:
            acknowledged = progress[1]
            emit("checkpoint", step=acknowledged, next_batch=batch_digest(data, progress[0]))

    try:
        while step < args.steps:
            if not args.sync_checkpoint:
                rank_zero_call(lambda: emit_committed(writer.check()), rank, flag)
            batch = np.array(data[cursor:cursor + GLOBAL_ROWS])
            batch_sha = batch_digest(data, cursor)
            model.qat = quantization if step + 1 >= args.qat_start else None
            started = time.monotonic()
            metrics = ranked_step(model, dense, sparse, params, batch, MICRO_ROWS,
                                  step + 1, device, rank, 2, reducer)
            if metrics is None:
                raise ValueError("packed update has no supervised labels")
            cursor += GLOBAL_ROWS
            step += 1
            live += metrics["live_inputs"]
            supervised += metrics["valid_targets"]
            if rank == 0:
                elapsed = time.monotonic() - started
                emit("update", step=step, **metrics, batch_sha256=batch_sha, live_total=live,
                     targets_total=supervised, seconds=elapsed,
                     targets_per_second=metrics["valid_targets"] / elapsed,
                     peak_bytes=torch.cuda.max_memory_allocated(),
                     peak_reserved_bytes=torch.cuda.max_memory_reserved())
            flag.fill_(int(stop_requested))
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            stopping = bool(flag.item())
            if step == 1 or step % args.checkpoint_every == 0 or step == args.steps or stopping:
                rank_rng = [None, None]
                dist.all_gather_object(rank_rng, (torch.get_rng_state(), torch.cuda.get_rng_state()))

                def save():
                    state = {
                        "identity": identity, "model": model.state_dict(), "dense": dense.state_dict(),
                        "sparse": sparse.state_dict(), "progress": (cursor, step, live, supervised),
                        "next_batch": batch_digest(data, cursor), "rank_rng": rank_rng,
                    }
                    if writer is None:
                        emit_committed(durable(args.run, state))
                    else:
                        writer.submit(state)
                        emit_committed(writer.committed)

                rank_zero_call(save, rank, flag)
            if stopping:
                break
        if not args.sync_checkpoint:
            rank_zero_call(lambda: emit_committed(writer.close()), rank, flag)
        if rank == 0:
            emit("finished", step=step, live=live, targets=supervised, stopped=stopping)
    finally:
        if writer is not None:
            writer.shutdown()


def main():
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
    parser.add_argument("--writer", choices=("native", "pinned"), default="native")
    parser.add_argument("--bucket", type=int, default=25, help="DDP bucket cap in MiB")
    parser.add_argument("--checkpoint-every", type=int, default=CHECKPOINT_EVERY)
    parser.add_argument("--qat", choices=("none", "w4", "full"), default="none")
    parser.add_argument("--qat-start", type=int, default=0, help="First absolute update with fake quantization")
    args = parser.parse_args()
    if args.sync_checkpoint and args.writer != "native":
        parser.error("the pinned writer uses single-flight saves")
    if args.steps < 1 or os.getenv("WORLD_SIZE") != "2" or os.getenv("LOCAL_WORLD_SIZE") != "2":
        parser.error("positive steps and a two-process local torchrun are required")
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=10))
    try:
        run(args, rank, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
