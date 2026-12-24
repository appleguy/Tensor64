"""Train the F128 L1 parent on two local CUDA ranks."""
import argparse
import hashlib
import json
import os
import signal
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from . import recipe_flags as RF
from .checkpoint import SingleFlight, durable
from .data import TOKENIZER_SHA, digest
from .distributed import make_reducer, ranked_step
from .qat import QAT
from .model import DENSE_WINDOW, HIST_SPEC, KEEP, PASSES, HOLD, HYBRID_SHARED, EXPERT_FORM, MOE_GAIN, CONTEXT, EXPERTS, EXPERT_HIDDEN, HASH_SALTS, PREGATE, ROUTER_IN16, R1, SHARED_FFN, TOPK, QAT_TILE
from .schedule import learning_rate, normalize as normalize_schedule
from .train import SPEC, batch_digest, optimizer_name, optimizers

# vctx: hold 32,768 positions per update and 16,384 per micro at any row width.
GLOBAL_ROWS = int(os.environ.get("T64_GLOBAL_ROWS", 32768 // CONTEXT))  # overlap arm: 320
MICRO_ROWS = int(os.environ.get("T64_MICRO_ROWS", 16384 // CONTEXT))
CHECKPOINT_EVERY = 32


def emit(event, **fields):
    print(json.dumps({"event": event, "wall": time.time(), **fields}, allow_nan=False), flush=True)


def rank_zero_call(operation, rank, flag, world):
    if world == 1:
        flag.zero_()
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
        raise RuntimeError("rank-zero checkpoint or run setup failed") from failure


def load_checkpoint(run, identity, data, model, dense, sparse, rank):
    checkpoint = torch.load(run / "latest.pt", map_location="cpu",
                            mmap=True, weights_only=True)
    progress = checkpoint["progress"]
    cursor, step, live, targets = progress
    if (identity != checkpoint["identity"] or not 0 <= cursor <= len(data)
            or min(step, live, targets) < 0 or targets > live
            or live > cursor * CONTEXT
            or len(checkpoint["rank_rng"]) != identity["world"]):
        raise ValueError("checkpoint identity or cursor differs")
    if checkpoint["next_batch"] != batch_digest(data, cursor):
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


def trajectory(args):
    """Identity of the exact math, data pin and optional arm schedule."""
    settings = execution(args.backend, "sync" if args.sync_checkpoint else args.writer,
                         args.bucket, args.checkpoint_every, args.qat, args.qat_start)
    identity = {
        "execution": settings,
        "spec": SPEC, "manifest": args.manifest_sha256, "ctx": CONTEXT,
        "moe": [EXPERTS, EXPERT_HIDDEN, TOPK],
        "passes": PASSES, "reads": 6 * PASSES + 3, "slots": 5 * PASSES + 3, "refinement": 128,
        "world": args.ranks, "global_rows": GLOBAL_ROWS, "micro": MICRO_ROWS,
        "grouped": True, "gqa": True, "seed": args.seed, "salts": HASH_SALTS,
        "torch": str(torch.__version__),
        "implementation": {p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
    }
    if SHARED_FFN:
        identity["shared_ffn"] = SHARED_FFN
    if PREGATE:
        identity["pregate"] = True
    if EXPERT_FORM != "std":
        identity["expert_form"] = [EXPERT_FORM, MOE_GAIN] + ([HYBRID_SHARED] if EXPERT_FORM in ("hybrid", "hybridpass") else []) + (["hold"] if HOLD else [])
    if ROUTER_IN16:
        identity["router_in16"] = True
    if QAT_TILE:
        identity["qat_tile"] = True
    opt = optimizer_name()
    if opt != "adamw":
        identity["opt"] = opt
    identity.update(RF.identity_fields())
    if KEEP:
        identity["keep"] = KEEP
    if HIST_SPEC:
        identity["hist"] = [HIST_SPEC, DENSE_WINDOW]
    schedule = getattr(args, "schedule", None)
    if schedule is not None:
        normalized = normalize_schedule(json.loads(Path(schedule).read_bytes()))
        if RF.WSD and normalized["kind"] != "wsd":
            raise ValueError("T64_WSD requires schedule kind wsd")
        identity["schedule"] = normalized
    elif RF.WSD:
        raise ValueError("T64_WSD requires a recorded schedule with kind wsd")
    fork = getattr(args, "fork", None)
    if fork is not None:
        raw = Path(fork).read_bytes()
        if schedule is None:
            raise ValueError("a recipe fork requires a recorded schedule")
        if hashlib.sha256(raw).hexdigest() != args.fork_sha256:
            raise ValueError("fork record digest differs")
        identity["fork"] = json.loads(raw)
        identity["fork_sha256"] = args.fork_sha256
    return identity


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
    identity = trajectory(args)
    world = identity["world"]
    flag = torch.zeros((), device=device, dtype=torch.int32)

    def prepare_run():
        if not args.resume:
            # A dir left by a crash before the first checkpoint may be reused; any checkpoint blocks.
            if args.run.exists() and any(args.run.glob("*.pt")):
                raise FileExistsError(f"{args.run} holds a checkpoint; use --resume")
            args.run.mkdir(parents=True, exist_ok=True)
            (args.run / "run-meta.json").write_text(json.dumps(identity, indent=2) + "\n")
        emit("initializing", pid=os.getpid(), **identity)

    rank_zero_call(prepare_run, rank, flag, world)
    kernel = args.backend if args.backend.startswith("ada") else "torch"
    model = R1(gqa=True, grouped=True, backend=kernel).to(device)
    quantization = QAT.mode(args.qat)
    dense, sparse, params = optimizers(model)
    cursor, step, live, supervised = (load_checkpoint(
        args.run, identity, data, model, dense, sparse, rank
    ) if args.resume else (0, 0, 0, 0))
    schedule = identity.get("schedule")
    if schedule is not None and args.steps != schedule["end_step"]:
        raise ValueError("stopping step must equal the recorded schedule end")
    if args.steps <= step or cursor + (args.steps - step) * GLOBAL_ROWS > len(data):
        raise ValueError("pinned stream cannot supply the requested remaining updates")

    reducer = make_reducer(model, params, args.bucket) if world > 1 and args.backend != "torch" else None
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
                rank_zero_call(lambda: emit_committed(writer.check()), rank, flag, world)
            batch = np.array(data[cursor:cursor + GLOBAL_ROWS])
            batch_sha = batch_digest(data, cursor)
            model.qat = quantization if step + 1 >= args.qat_start else None
            started = time.monotonic()
            update_lr = learning_rate(schedule, step + 1) if schedule is not None else None
            metrics = ranked_step(model, dense, sparse, params, batch, MICRO_ROWS,
                                  step + 1, device, rank, world, reducer, lr=update_lr)
            if metrics is None:
                raise ValueError("packed update has no supervised labels")
            if metrics["routed_slots_by_site"] != [TOPK*metrics["live_inputs"]]*model.route_ema.size(0):
                raise ArithmeticError("route loss")
            cursor += GLOBAL_ROWS
            step += 1
            live += metrics["live_inputs"]
            supervised += metrics["valid_targets"]
            keep_log = {}
            if KEEP:
                keep_log["keep_mass_by_pass"] = (model.keep_mass / max(model.keep_fwd, 1)).view(PASSES, 5).mean(1).tolist()
                model.keep_mass.zero_(); model.keep_fwd = 0
            if rank == 0:
                elapsed = time.monotonic() - started
                emit("update", step=step, **metrics, **keep_log, batch_sha256=batch_sha, live_total=live,
                     targets_total=supervised, seconds=elapsed,
                     targets_per_second=metrics["valid_targets"] / elapsed,
                     peak_bytes=torch.cuda.max_memory_allocated() if device.type == "cuda" else 0,
                     peak_reserved_bytes=torch.cuda.max_memory_reserved() if device.type == "cuda" else 0)
            flag.fill_(int(stop_requested))
            if world > 1:
                dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            stopping = bool(flag.item())
            if step == 1 or step % args.checkpoint_every == 0 or step == args.steps or stopping:
                if world == 1:
                    rank_rng = [(torch.get_rng_state(),
                                 torch.cuda.get_rng_state() if device.type == "cuda" else None)]
                else:
                    rank_rng = [None] * world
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

                rank_zero_call(save, rank, flag, world)
            if stopping:
                break
        if not args.sync_checkpoint:
            rank_zero_call(lambda: emit_committed(writer.close()), rank, flag, world)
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
    parser.add_argument("--ranks", type=int, choices=(1, 2), default=2,
                        help="one independent model or the original two-rank dual run")
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--schedule", type=Path, help="JSON learning-rate schedule pinned in the identity")
    parser.add_argument("--fork", type=Path, help="JSON recipe-fork record pinned by --fork-sha256")
    parser.add_argument("--fork-sha256", help="SHA-256 of the recipe-fork record")
    args = parser.parse_args()
    if args.sync_checkpoint and args.writer != "native":
        parser.error("the pinned writer uses single-flight saves")
    if args.steps < 1:
        parser.error("positive steps are required")
    if args.ranks == 2:
        if os.getenv("WORLD_SIZE") != "2" or os.getenv("LOCAL_WORLD_SIZE") != "2":
            parser.error("a two-process local torchrun is required for two ranks")
        rank = int(os.environ["LOCAL_RANK"])
    else:
        if os.getenv("WORLD_SIZE") not in (None, "1") or os.getenv("LOCAL_WORLD_SIZE") not in (None, "1"):
            parser.error("a single direct process is required for one rank")
        rank = 0
    device = torch.device(args.device, rank)
    torch.cuda.set_device(device)
    if args.ranks > 1:
        dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=10))
    try:
        run(args, rank, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
