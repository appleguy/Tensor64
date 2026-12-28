"""LightningModule around one Tensor64 N1 update (manual optimization, one GPU)."""
from __future__ import annotations

import hashlib
import inspect
import json
import os
import subprocess
import time
from pathlib import Path

import lightning.pytorch as pl
import numpy as np
import torch
from torch.utils.data import DataLoader

from .identity import sha256_file
from .trace import trim
from .kd_adapter import METRIC_KEYS
from .lineage import check_lineage_identity, validate_lineage


def atomic_torch_save(path: Path, payload) -> str:
    """torch.save to a temporary sibling, fsync, rename. Returns the file's sha256."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    try:
        with tmp.open("wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        digest = sha256_file(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return digest


def state_digest(base, sparse) -> str:
    """Hash every parameter, buffer and sparse-state tensor in a fixed order."""
    h = hashlib.sha256()
    tensors = list(base.state_dict().items()) + [("sparse." + k, v) for k, v in sorted(sparse.state_dict().items())]
    for name, tensor in tensors:
        h.update(name.encode())
        h.update(str(tensor.dtype).encode())
        h.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def _check_release(command, step):
    """Only a successful, exact response requests an in-stage restart."""
    try:
        result = subprocess.run([command, str(step)], stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        print(f"N1 release check at {step} failed ({type(exc).__name__}), continuing", flush=True)
        return False
    if result.returncode:
        print(f"N1 release check at {step} returned {result.returncode}, continuing", flush=True)
        return False
    return result.stdout == b"upgrade"


class FullN1(pl.LightningModule):
    """One dataloader item is one global update. Tensor64 keeps backward, global clipping,
    the dense optimizers, the sparse Engram row update and routing balance inside ranked_step."""

    def __init__(self, *, base, dense, sparse, params, lib, data, rows, micro, schedule,
                 identity, output, export_meta, checkpoint_every, stop_at, updates, resume_path=None, kd=None, recovery=None,
                 lineage=None, diagnostic_end=None):
        super().__init__()
        self.lineage = validate_lineage(lineage)
        self.model = base
        self.automatic_optimization = False
        self.dense = dense
        # Older pinned reducers own backward. Newer ones delegate to Lightning
        # so precision, strategy and profiling hooks all see the same loss.
        self._delegate_backward = "backward" in inspect.signature(lib.distributed.ranked_step).parameters
        self.sparse = sparse
        self.params = params
        self.lib = lib                      # object with .distributed and .schedule
        self.data = data
        if kd is not None:
            kd.accept(data)                                  # once: alignment and shift on a fixed sample
        self.rows = rows
        self.micro = micro
        self.schedule = schedule
        self.identity = dict(identity)
        if self.lineage is not None:
            self.identity["lineage"] = self.lineage
            self.identity.setdefault("schedule", schedule)
        self.output = Path(output)
        self.export_meta = export_meta      # run_id and combined graph_sha
        self.checkpoint_every = checkpoint_every
        self.stop_at = stop_at
        self.updates = updates
        self.resume_path = resume_path
        self.recovery = recovery
        self.release_requested = False
        self.diagnostic_end = diagnostic_end
        self.kd = kd                        # optional KDStep (kd_adapter); None = the unmodified CE path
        self.loader_seed = int(identity.get("seed", 0))
        # Own generator: iter() draws its base seed from it, never from the global CPU RNG.
        self.loader_generator = torch.Generator().manual_seed(self.loader_seed)
        self._expect_rng = None             # RNG state restored on load, checked at the first update
        self.restart = None                 # observed on load: checkpoint hash, progress, first batch
        self.parameter_ids = tuple(map(id, base.parameters()))
        self.progress = dict(cursor=0, step=0, live=0, supervised=0)
        self.history = []                   # per-update records of this process
        self.last_checkpoint = None
        self.last_export = None
        self.last_export_sha = None
        self._reducer = None

    # --- data -------------------------------------------------------------
    def train_dataloader(self):
        # Absolute update ordinals. A resume starts at the saved update.
        return DataLoader(range(self.progress["step"], self.stop_at), batch_size=None,
                          shuffle=False, num_workers=0, generator=self.loader_generator)

    def rng_digests(self):
        digest = lambda t: hashlib.sha256(t.numpy().tobytes()).hexdigest()
        cuda = torch.cuda.is_available()
        return dict(cpu=digest(torch.get_rng_state()), loader=digest(self.loader_generator.get_state()),
                    cuda=[digest(s) for s in torch.cuda.get_rng_state_all()] if cuda else None)

    def next_batch_digest(self, cursor):
        return hashlib.sha256(self.data[cursor:cursor + self.rows].tobytes()).hexdigest()

    def _rows_at(self, cursor, step):
        """This update's rows. T64_DATA_PREFETCH=1 (tensor64-trainspeed 12-24, default 0): read and validate the
        next update's rows on one helper thread while the GPU runs this one. The Megatron planes() checks cost
        ~17 ms per 64 rows on the main thread, with the GPU idle, on the 4090. Same rows in the same order; a read
        error surfaces at the update that needs the rows, as before."""
        ahead, self._ahead = getattr(self, "_ahead", None), None
        if ahead is not None and ahead[0] == cursor:
            rows = ahead[1].result()
        else:
            rows = np.array(self.data[cursor:cursor + self.rows])
        if getattr(self, "_prefetch", None) is None:
            self._prefetch = os.environ.get("T64_DATA_PREFETCH", "0") == "1"
        if self._prefetch and step < self.stop_at:
            if getattr(self, "_pool", None) is None:
                from concurrent.futures import ThreadPoolExecutor
                self._pool = ThreadPoolExecutor(1, thread_name_prefix="t64-rows")
            nxt = cursor + self.rows
            self._ahead = (nxt, self._pool.submit(lambda: np.array(self.data[nxt:nxt + self.rows])))
        return rows

    # --- Lightning hooks --------------------------------------------------
    def configure_optimizers(self):
        return [self.dense.muon, self.dense.adamw]

    def on_train_start(self):
        if tuple(map(id, self.model.parameters())) != self.parameter_ids:
            raise RuntimeError("Trainer replaced N1 parameter identities")
        self.model.train(True)

    def training_step(self, batch, batch_idx):
        step = self.progress["step"] + 1
        if batch != step - 1:
            raise RuntimeError(f"Expected update {step - 1}, got {batch}")
        if self._expect_rng is not None:
            # After a resume nothing may have consumed the RNGs between load and the first update,
            # and the loader generator (reseeded, one iter() draw) must equal the saved state.
            expect, self._expect_rng = self._expect_rng, None
            if not torch.equal(torch.get_rng_state(), expect["rng"]):
                raise RuntimeError("Global CPU RNG changed between checkpoint load and first update")
            if not torch.equal(self.loader_generator.get_state(), expect["loader"]):
                raise RuntimeError("DataLoader generator state differs from the checkpoint")
        started = time.perf_counter()
        muon, adamw = self.optimizers()
        cursor = self.progress["cursor"]
        rows = self._rows_at(cursor, step)
        if len(rows) != self.rows:
            raise RuntimeError("Packed data ended before the requested update")
        digest = hashlib.sha256(rows.tobytes()).hexdigest()
        if self.restart is not None and self.restart["next_batch_sha256"] is None:
            self.restart["next_batch_sha256"] = digest
        lr = self.lib.schedule.learning_rate(self.schedule, step)
        device = self.model.embedding.weight.device
        dense = type(self.dense)(muon, adamw)
        rank, world = self.trainer.global_rank, self.trainer.world_size
        if world > 1 and self._reducer is None:
            self._reducer = self.lib.distributed.make_reducer(self.model, self.params)
        kwargs = {"backward": self.manual_backward} if self._delegate_backward else {}
        if self.kd is None:
            if "reply" in self.identity:
                kwargs["prompt_weight"] = self.identity["reply"]["prompt_weight"]
            metrics = self.lib.distributed.ranked_step(
                self.model, dense, self.sparse, self.params, rows, self.micro, step, device, rank, world,
                self._reducer, lr=lr, **kwargs)
        else:
            metrics = self.kd.step(self.lib, self.model, dense, self.sparse, self.params, rows, self.micro,
                                   step, device, cursor, lr, **kwargs)
        if metrics is None:
            raise RuntimeError(f"Update {step} has no valid targets")
        cuda = device.type == "cuda"
        if cuda:
            torch.cuda.synchronize(device)     # the update must be finished before it is timed
        seconds = time.perf_counter() - started
        p = self.progress
        p.update(cursor=cursor + self.rows, step=step, live=p["live"] + metrics["live_inputs"],
                 supervised=p["supervised"] + metrics["valid_targets"])
        self.history.append(dict(step=step, loss=metrics["loss"], grad_norm=metrics["grad_norm"],
                                 lr=lr, engram_lr=lr*self.lib.distributed.RF.ENGRAM_LR,
                                 valid_targets=metrics["valid_targets"],
                                 live_inputs=metrics["live_inputs"], batch_sha256=digest,
                                 seconds=seconds, targets_per_second=metrics["valid_targets"] / seconds,
                                 peak_bytes=torch.cuda.max_memory_allocated(device) if cuda else None,
                                 peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if cuda else None,
                                 **({k: metrics[k] for k in METRIC_KEYS if k in metrics} if self.kd else {})))
        if "reply" in self.identity:
            self.history[-1].update({k: metrics[k] for k in ("reply_ce", "reply_targets", "prompt_targets")})

    def on_train_batch_end(self, outputs, batch, batch_idx):
        step = self.progress["step"]
        record = self.history[-1]
        pkm = getattr(self.model, "pkm", None)
        if pkm is not None and (step % 256 == 0 or step == self.stop_at):
            record.update(pkm.usage())  # slot use over the updates since the last such record
            if hasattr(pkm, "deep"):
                record.update({f"{key}_deep": value for key, value in pkm.deep.usage().items()})
        if self.trainer.is_global_zero:
            with (self.output / "steps.jsonl").open("a") as log:
                log.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
            if self.trainer.logger is not None and self.trainer.is_global_zero:
                from . import mlflow_hook
                if mlflow_hook.due(step, self.stop_at):
                    mlflow_hook.log_step(self.trainer.logger, record)
        if self.diagnostic_end is not None and step >= self.diagnostic_end and not self.trainer.should_stop:
            raise RuntimeError("The diagnostic callback did not stop at the end of its window")
        if self.diagnostic_end is None and (step % self.checkpoint_every == 0 or step == self.stop_at):
            self.save_milestone()

    # --- checkpoint and export -------------------------------------------
    def stage_restart(self):
        if self.recovery and self.recovery.loaded:
            return self.recovery.loaded["restart"]
        return self.restart

    def save_milestone(self):
        step = self.progress["step"]
        if self.recovery and step < self.stop_at:
            progress = [int(self.progress[k]) for k in ("cursor","step","live","supervised")]
            self.recovery.save(self.trainer.save_checkpoint,progress,self.stage_restart(),zero=self.trainer.is_global_zero,barrier=self.trainer.strategy.barrier)
            # The active marker, trace, optimizer and next-batch digest are now committed.
            if command := os.environ.get("N1_CHECK_RELEASE"):
                trainer = self.trainer
                upgrade = trainer.is_global_zero and _check_release(command, step)
                if trainer.strategy.broadcast(upgrade):
                    if getattr(self, "_pool", None) is not None:
                        self._pool.shutdown(wait=True)
                        self._pool = self._ahead = None
                    self.release_requested = True
                    if trainer.logger is not None:
                        trainer.logger._t64_restarting = True
                    trainer.should_stop = True
            return
        path = self.output / "checkpoints" / f"step-{step:08d}.ckpt"
        zero = self.trainer.is_global_zero
        if zero:
            path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name("." + path.name + ".tmp")
        try:
            self.trainer.save_checkpoint(tmp)        # collective; only rank 0 writes
            if zero:
                with tmp.open("rb") as handle:
                    os.fsync(handle.fileno())
                os.replace(tmp, path)
                if self.recovery:
                    from .recovery import sync_dir
                    sync_dir(path.parent)
        finally:
            if zero:
                tmp.unlink(missing_ok=True)
        self.last_checkpoint = path
        p = self.progress
        self.last_export = self.output / "export" / "model.pt"
        if zero:
            export = {"model": {k: v.detach().cpu().clone().contiguous() for k, v in self.model.state_dict().items()},
                      **self.export_meta,
                      "topk": int(self.lib.model.TOPK),
                      "progress": [int(p["cursor"]), int(p["step"]), int(p["live"]), int(p["supervised"])]}
            self.last_export_sha = atomic_torch_save(self.last_export, export)
        self.trainer.strategy.barrier()

    def on_save_checkpoint(self, checkpoint):
        p = self.progress
        cuda = torch.cuda.is_available()
        checkpoint["topk"] = int(self.lib.model.TOPK)   # console_gap.sh reads it
        checkpoint["env"] = self.export_meta.get("env")   # every T64_ trainer setting, for export
        checkpoint["n1"] = dict(
            identity=self.identity, progress=[int(p["cursor"]), int(p["step"]), int(p["live"]), int(p["supervised"])],
            sparse=self.sparse.state_dict(), rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state() if cuda else torch.get_rng_state(),
            cuda_rng_all=[s.clone() for s in torch.cuda.get_rng_state_all()] if cuda else None,
            loader_rng=self.loader_generator.get_state(),
            next_batch=self.next_batch_digest(p["cursor"]),
            **({"kd": self.kd.checkpoint_state(p["cursor"], self.rows, self.data)} if self.kd else {}))

        if self.recovery and p["step"] < self.stop_at:
            checkpoint["n1"].update(recovery_stage=self.recovery.stage,
                                    recovery_parent=self.stage_restart())

    def on_load_checkpoint(self, checkpoint):
        saved = checkpoint.get("n1")
        if saved is None:
            raise RuntimeError("Not an N1 checkpoint")
        saved_kd = (saved["identity"].get("kd") or {}).get("config_sha256")
        current_kd = self.kd.config_sha256 if self.kd is not None and self.kd.on else None
        parent = self.lineage is not None and saved["identity"].get("lineage") != self.lineage
        if parent and "parent_kd_config_sha256" in self.lineage:
            from .kd_identity import END_SENTINEL
            end = self.rows * self.lineage["parent_step"]
            if (self.kd is not None or saved["progress"][:2] != [end, self.lineage["parent_step"]]
                    or saved.get("kd") != dict(cursor=end, next_chunk_sha256=END_SENTINEL(end))):
                raise RuntimeError("Expected a finished KD prefix at the CE restart cursor")
        elif saved_kd != current_kd:
            raise RuntimeError(f"KD config sha256 differs: checkpoint {saved_kd!r}, run {current_kd!r}")
        check_lineage_identity(saved["identity"], self.identity, self.lineage)
        if parent:
            if self.resume_path is None:
                raise RuntimeError("lineage parent resume requires a parent checkpoint path")
            if sha256_file(self.resume_path) != self.lineage["parent_checkpoint_sha256"]:
                raise RuntimeError("Checkpoint sha256 differs from lineage parent checkpoint")
        if (getattr(self, "export_meta", {}).get("env") or {}).get("T64_ATTN_GATE_START") == "graft":
            from .attn_gate import graft
            graft(checkpoint, self.model, [self.dense.muon, self.dense.adamw], "graft")
        # Lightning's loop counters count both optimizers and a mid-epoch save looks like a finished
        # epoch. The update counter in "n1" and a dataloader starting at that update replace them.
        checkpoint.pop("loops", None)
        cursor, step, live, supervised = saved["progress"]
        if self.recovery:
            self.recovery.verify_loaded(saved)
        if self.next_batch_digest(cursor) != saved["next_batch"]:
            raise RuntimeError("Checkpoint next-batch digest differs from the data")
        if step >= self.stop_at:
            raise RuntimeError("Checkpoint is already at or past the requested stop")
        if self.kd is not None:
            self.kd.check_resume(saved.get("kd"), cursor, self.rows, self.data)
        log = self.output / "steps.jsonl"
        if self.trainer.is_global_zero:
            trim(log, step)
        self.trainer.strategy.barrier()
        self.sparse.load_state_dict(saved["sparse"])
        self.restart = dict(checkpoint_sha256=sha256_file(self.resume_path) if self.resume_path else None,
                            progress=[int(cursor), int(step), int(live), int(supervised)],
                            next_batch_sha256=None)
        torch.set_rng_state(saved["rng"])
        if torch.cuda.is_available() and saved.get("cuda_rng_all") is not None:
            torch.cuda.set_rng_state_all(saved["cuda_rng_all"])
        self.loader_generator.manual_seed(self.loader_seed)   # iter() redraws once, as in the original run
        self._expect_rng = dict(rng=saved["rng"], loader=saved["loader_rng"])
        self.progress = dict(cursor=cursor, step=step, live=live, supervised=supervised)
