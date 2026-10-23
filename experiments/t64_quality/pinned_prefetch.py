"""Bounded PyTorch pinned-memory prefetch, drained at optimizer-step boundaries."""
import torch


def prefetch_batches(draw_cpu, count, device):
    """Draw exactly count batches; never advance a checkpoint's sampler past a step.

    CUDA owns two pinned slots and a copy stream. A slot's copy event completes
    before CPU overwrite; device tensors are recorded on the consumer stream.
    CPU/MPS are the deterministic reference path (no CUDA initialization).
    The caller must exhaust the iterator before saving sampler state.
    """
    if device.type != "cuda":
        for _ in range(count):
            yield tuple(t.to(device) for t in draw_cpu())
        return
    stream = torch.cuda.Stream(device=device)
    hosts, events = [None, None], [None, None]

    def schedule(i):
        slot = i % 2
        if events[slot] is not None:
            events[slot].synchronize()  # H2D must finish before host slot reuse.
        batch = draw_cpu()
        if hosts[slot] is None:
            hosts[slot] = tuple(torch.empty_like(t, device="cpu", pin_memory=True) for t in batch)
        for pinned, src in zip(hosts[slot], batch):
            if pinned.shape != src.shape or pinned.dtype != src.dtype or src.device.type != "cpu":
                raise ValueError("pinned_prefetch requires fixed-shape CPU batches")
            pinned.copy_(src)
        with torch.cuda.stream(stream):
            result = tuple(t.to(device, non_blocking=True) for t in hosts[slot])
            event = torch.cuda.Event()
            event.record(stream)
        events[slot] = event
        return result, event

    if count <= 0:
        return
    pending = schedule(0)
    try:
        for i in range(count):
            batch, ready = pending
            consumer = torch.cuda.current_stream(device)
            consumer.wait_event(ready)
            for tensor in batch:
                tensor.record_stream(consumer)
            if i + 1 < count:
                pending = schedule(i + 1)
            yield batch
    finally:
        stream.synchronize()  # pinned storage can be reclaimed even after exceptions.
