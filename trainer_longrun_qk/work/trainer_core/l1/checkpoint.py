"""Immutable single-flight checkpoints with atomic durable publication."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import tempfile
import torch


def snapshot(x):
    """Only the R1 schema. Detach+copy even for CPU leaves. Reject unreviewed mutable objects."""
    if isinstance(x, torch.Tensor):
        if x.layout != torch.strided:
            raise TypeError(x.layout)
        return x.detach().to("cpu",non_blocking=False,copy=True)
    if type(x) in (dict,OrderedDict):
        out=type(x)((k,snapshot(v)) for k,v in x.items())
        if hasattr(x,"_metadata"):out._metadata=snapshot(x._metadata)
        return out
    if type(x) in (list,tuple):return type(x)(snapshot(v) for v in x)
    if type(x) in (str,torch.torch_version.TorchVersion):return x
    if x is None or type(x) in (int,float,bool,bytes,torch.dtype,torch.device):return x
    raise TypeError(type(x))


def durable(run, state):
    v=os.statvfs(run)
    if v.f_bavail*v.f_frsize < 30*1024**3:
        raise OSError("run free space below 30 GiB, preserving durable checkpoint")
    # A single owning process, private checkpoint dir and local POSIX filesystem.
    with tempfile.NamedTemporaryFile(dir=run,prefix=".snapshot-",delete=False) as f:
        tmp=Path(f.name)
        try:
            torch.save(state,f)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp,run/"latest.pt")
        fd=os.open(run,os.O_RDONLY)
        try:os.fsync(fd)
        finally:os.close(fd)
    finally:tmp.unlink(missing_ok=True)
    return state["progress"]


class SingleFlight:
    """Call check() per update. Only a successful result means durable progress."""

    def __init__(self, run, write=durable):
        self.run=Path(run)
        self.write=write
        self.pool=ThreadPoolExecutor(max_workers=1)
        self.future=None
        self.committed=None

    def check(self, wait=False):
        if self.future is not None and (wait or self.future.done()):
            self.committed=self.future.result()
            self.future=None
        return self.committed

    def submit(self, state):
        self.check(wait=True)
        frozen=snapshot(state)
        self.future=self.pool.submit(self.write,self.run,frozen)

    def close(self):
        try:
            return self.check(wait=True)
        finally:
            self.shutdown()

    def shutdown(self):
        self.pool.shutdown(wait=True)
