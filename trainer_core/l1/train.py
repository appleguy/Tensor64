"""Unified trainer entry point for L1 R1's different data and step contract."""
import argparse
import hashlib
import json
import math
import os
import signal
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import digest
from .model import CONTEXT, HASH_SALTS, R1
from .qat import QAT

SPEC = "2f7a5e2ab6c2f37c935143cdc1b2cd91867afde4caf52e80f4ddd93d745b1b8a"


class RowAdam:
    def __init__(self, table):
        self.table = table
        self.m = torch.zeros_like(table)
        self.v = torch.zeros_like(table)
        self.t = torch.zeros(len(table), dtype=torch.int32, device=table.device)

    @torch.no_grad()
    def update(self, grad, coefficient, lr):
        ids = grad.indices()[0]
        g = grad.values() * coefficient
        t = self.t[ids] + 1
        m = self.m[ids].lerp(g, .1)
        v = self.v[ids].mul(.95).addcmul(g, g, value=.05)
        correction = (1 - .95 ** t.float()).sqrt()
        delta = (m / (1 - .9 ** t.float())[:, None]) / (
            v.sqrt() / correction[:, None] + 1e-8
        )
        self.table.index_copy_(0, ids, self.table[ids] - lr * delta)
        self.m.index_copy_(0, ids, m)
        self.v.index_copy_(0, ids, v)
        self.t.index_copy_(0, ids, t)

    def state_dict(self):
        return {"m": self.m, "v": self.v, "t": self.t}

    def load_state_dict(self, state):
        self.m.copy_(state["m"])
        self.v.copy_(state["v"])
        self.t.copy_(state["t"])


def optimizers(model):
    sparse = model.engram.rows.weight
    wd, no_decay = [], []
    for name, param in model.named_parameters():
        if param is sparse:
            continue
        if param.ndim >= 2 and name not in {"embedding.weight", "engram.filter",
                                           "attention_gain", "ffn_gain", "reread_gain"}:
            wd.append(param)
        else:
            no_decay.append(param)
    adam = torch.optim.AdamW(
        [{"params": wd, "weight_decay": .1}, {"params": no_decay, "weight_decay": 0}],
        betas=(.9, .95), eps=1e-8, fused=model.embedding.weight.is_cuda,
    )
    return adam, RowAdam(sparse), no_decay + wd


def train_step(model, dense, sparse, params, batch, micro, step, device):
    targets = int(batch[:, 4].sum())
    if not targets:
        return None
    model.zero_grad(set_to_none=True)
    load = torch.zeros_like(model.route_ema, dtype=torch.int64)
    ce_sum = torch.zeros((), device=device)
    for start in range(0, len(batch), micro):
        chunk = batch[start:start + micro]
        if not chunk[:, 4].any():
            continue
        x, y, seg, pos, mask = torch.as_tensor(chunk, device=device, dtype=torch.long).unbind(1)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits, counts = model(x, seg, pos)
        ce = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none")
        loss = (ce * mask.flatten()).sum()
        (loss / targets).backward()
        ce_sum.add_(loss.detach())
        load.add_(counts)
    grad = model.engram.rows.weight.grad
    if grad is not None:
        grad = grad.coalesce()
    squares = [p.grad.float().norm().square() for p in params if p.grad is not None]
    if grad is not None:
        squares.append(grad.values().float().norm().square())
    norm = torch.stack(squares).sum().sqrt()
    loss_value, norm_value = (torch.stack((ce_sum / targets, norm))).tolist()
    if not (math.isfinite(loss_value) and math.isfinite(norm_value)):
        raise RuntimeError(f"nonfinite loss or grad at step {step}")
    lr = .0003 * min(step / 256, 1)
    coefficient = min(1.0, 1.0 / max(norm_value, 1e-6))
    torch._foreach_mul_([p.grad for p in params if p.grad is not None], coefficient)
    for group in dense.param_groups:
        group["lr"] = lr
    dense.step()
    if grad is not None:
        sparse.update(grad, coefficient, lr)
    model.balance(load)
    return {"loss": loss_value, "grad_norm": norm_value, "lr": lr, "valid_targets": targets,
            "live_inputs": int((batch[:, 2] >= 0).sum()), "routed_slots_by_site": load.sum(1).tolist()}


def batch_digest(data, cursor):
    return hashlib.sha256(data[cursor:cursor + 256].tobytes()).hexdigest()


def atomic_save(run, state):
    staging, final = run / ".checkpoint.tmp", run / "latest.pt"
    with staging.open("wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(staging, final)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--micro", default=8, type=int)
    ap.add_argument("--steps", default=256, type=int)
    ap.add_argument("--checkpoint-every", default=16, type=int)
    ap.add_argument("--seed", default=73, type=int)
    ap.add_argument("--refinement", default=128, choices=(64, 128), type=int)
    ap.add_argument("--gqa", action="store_true")
    ap.add_argument("--grouped", action="store_true")
    ap.add_argument("--qat", default="none", choices=("none", "w4", "full"))
    ap.add_argument("--qat-start", default=0, type=int)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    if min(a.micro, a.steps, a.checkpoint_every) < 1:
        ap.error("positive step and batch sizes required")
    if a.qat_start < 0:
        ap.error("--qat-start must be non-negative")
    qat = QAT.mode(a.qat)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(a.seed)
    a.run.mkdir(parents=True, exist_ok=a.resume)
    manifest = a.data / "manifest.json"
    raw = a.data / "train.npy"
    manifest_sha = digest(manifest)
    if json.loads(manifest.read_text())["train"]["sha256"] != digest(raw):
        raise RuntimeError("training data differs from pinned manifest")
    data = np.load(raw, mmap_mode="r")
    identity = {"spec": SPEC, "manifest": manifest_sha, "ctx": CONTEXT, "passes": 3,
                "reads": 21, "slots": 18, "refinement": a.refinement, "micro": a.micro,
                "gqa": a.gqa, "grouped": a.grouped, "seed": a.seed, "salts": HASH_SALTS,
                "torch": str(torch.__version__),
                "implementation": {p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))}}
    if qat is not None:
        identity["qat"] = {"mode": a.qat, "start": a.qat_start}
    print(json.dumps({"event": "initializing", "pid": os.getpid(), **identity}), flush=True)
    model = R1(a.refinement, gqa=a.gqa, grouped=a.grouped).to(device)
    dense, sparse, params = optimizers(model)
    cursor, step, live, supervised = 0, 0, 0, 0
    if a.resume:
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            state = torch.load(a.run / "latest.pt", map_location="cpu", weights_only=True)
        cursor, step, live, supervised = state["progress"]
        if identity != state["identity"] or batch_digest(data, cursor) != state["next_batch"]:
            raise RuntimeError("checkpoint identity or next batch differs")
        model.load_state_dict(state["model"])
        dense.load_state_dict(state["dense"])
        sparse.load_state_dict(state["sparse"])
        torch.set_rng_state(state["rng"])
        if torch.cuda.is_available():
            torch.cuda.set_rng_state(state["cuda_rng"])
        del state
        if qat is not None and step >= a.qat_start:
            model.qat = qat
    else:
        (a.run / "run-meta.json").write_text(json.dumps(identity, indent=2) + "\n")
    (a.run / "trainer.pid").write_text(f"{os.getpid()}\n")
    stop = False

    def request_stop(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, request_stop)
    while step < a.steps and cursor + 256 <= len(data) and not stop:
        started = time.monotonic()
        if qat is not None:
            model.qat = qat if step + 1 >= a.qat_start else None
        batch = np.array(data[cursor:cursor + 256])
        cursor += 256
        metrics = train_step(model, dense, sparse, params, batch, a.micro, step + 1, device)
        if metrics is None:
            continue
        step += 1
        live += metrics["live_inputs"]
        supervised += metrics["valid_targets"]
        elapsed = time.monotonic() - started
        print(json.dumps({"event": "update", "step": step, **metrics, "live_total": live,
                          "targets_total": supervised, "seconds": elapsed,
                          "targets_per_second": metrics["valid_targets"] / elapsed,
                          "peak_bytes": torch.cuda.max_memory_allocated()
                          if torch.cuda.is_available() else 0}), flush=True)
        if step == 1 or step % a.checkpoint_every == 0 or step == a.steps or stop or cursor + 256 > len(data):
            atomic_save(a.run, {"model": model.state_dict(), "dense": dense.state_dict(),
                                 "sparse": sparse.state_dict(), "identity": identity,
                                 "progress": (cursor, step, live, supervised),
                                 "next_batch": batch_digest(data, cursor), "rng": torch.get_rng_state(),
                                 "cuda_rng": torch.cuda.get_rng_state()
                                  if torch.cuda.is_available() else torch.get_rng_state()})
            print(json.dumps({"event": "checkpoint", "step": step, "next_batch": batch_digest(data, cursor)}),
                  flush=True)
    print(json.dumps({"event": "finished", "step": step, "live": live, "targets": supervised,
                      "stopped": stop, "exhausted": cursor + 256 > len(data)}), flush=True)


if __name__ == "__main__":
    main()
