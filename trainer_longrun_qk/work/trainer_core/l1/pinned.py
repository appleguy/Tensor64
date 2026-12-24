"""Single-flight R1 snapshot. Reuse one pinned host staging area and PyTorch's direct path zip writer.
Only the caller's CUDA stream may be mutating the R1 leaves at the call boundary.
"""

from collections import OrderedDict
from pathlib import Path
import os
import tempfile
import time
import torch
from .checkpoint import SingleFlight, snapshot


def durable_path(run, state):
    """Local POSIX only. The secure scratch name ends in .pt for the C++ archive writer."""
    stat = os.statvfs(run)
    if stat.f_bavail*stat.f_frsize < 30*1024**3:
        raise OSError("run free space below 30 GiB, preserving durable checkpoint")
    fd, raw = tempfile.mkstemp(dir=run, prefix="pending-", suffix=".pt")
    path = Path(raw)
    try:
        # The file remains the same inode while torch.save truncates and writes it.
        torch.save(state, path)
        if os.fstat(fd).st_ino != path.stat().st_ino:
            raise OSError("archive writer replaced the inode")
        os.fsync(fd)
        os.replace(path, run / "latest.pt")
        d = os.open(run, os.O_DIRECTORY | os.O_RDONLY)
        try:
            os.fsync(d)
        finally:
            os.close(d)
    finally:
        os.close(fd)
        path.unlink(missing_ok=True)
    return state["progress"]


class PinnedSingleFlight(SingleFlight):
    def __init__(self, run, write=durable_path):
        super().__init__(run, write=write)
        self.buffers = {}
        self.metrics = []

    def _stage(self, x, path, devices):
        if torch.is_tensor(x):
            if x.layout != torch.strided:
                raise TypeError(x.layout)
            if x.device.type == "cpu":
                return snapshot(x)
            if x.device.type != "cuda":
                raise ValueError(x.device)
            devices.add(x.device)
            if len(devices) > 1:
                raise ValueError("single producer GPU required")
            if path not in self.buffers:
                self.buffers[path] = torch.empty_like(x, device="cpu", pin_memory=True)
            buf = self.buffers[path]
            if buf.dtype != x.dtype or buf.shape != x.shape or buf.stride() != x.stride():
                raise ValueError("unexpected change in checkpoint geometry")
            buf.copy_(x.detach(), non_blocking=True)
            return buf
        if type(x) in (dict, OrderedDict):
            data = type(x)((k, self._stage(v, path + (k,), devices)) for k, v in x.items())
            if hasattr(x, "_metadata"):
                data._metadata = snapshot(x._metadata)
            return data
        if type(x) in (list, tuple):
            return type(x)(self._stage(v, path + (i,), devices) for i, v in enumerate(x))
        return snapshot(x)

    def _publish(self, event, data, started, staged, transfer):
        if event is not None:
            event.synchronize()
        copied = time.perf_counter()
        done = self.write(self.run, data)
        self.metrics.append(
            dict(
                step=done[1],
                stage_s=staged - started,
                ready_s=copied - started,
                dma_ms=transfer.elapsed_time(event) if event is not None else 0,
                write_s=time.perf_counter() - copied,
            )
        )
        return done

    @torch.no_grad()
    def submit(self, state):
        self.check(wait=True)
        t0 = time.perf_counter()
        devices = set()
        # Record after staging completes on the same stream as optimizer and balance().
        start = None
        if torch.cuda.is_available():
            start = torch.cuda.Event(enable_timing=True)
            start.record()
        staged = self._stage(state, (), devices)
        end = None
        if devices:
            if torch.device("cuda", torch.cuda.current_device()) != next(iter(devices)):
                raise ValueError("wrong current CUDA device")
            end = torch.cuda.Event(enable_timing=True)
            end.record()
        self.future = self.pool.submit(self._publish, end, staged, t0, time.perf_counter(), start)

    def shutdown(self):
        super().shutdown()
        self.buffers.clear()
