"""R1 supervised-target update on one device or across local data-parallel ranks."""
from contextlib import nullcontext

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F


def sum_dense(params, device, bucket_elements=8 * 1024**2):
    """Keep the collective sequence identical even when a rank has no labels."""
    buf, count = [], 0
    def reduce_bucket():
        flat = torch.cat([p.grad.flatten() for p in buf])
        dist.all_reduce(flat)
        for param, grad in zip(buf, flat.split([p.numel() for p in buf])):
            param.grad.copy_(grad.view_as(param))
    for p in params:
        if p.device != device or p.dtype != torch.float32:
            raise ValueError("R1 dense reduction requires FP32 master weights on the rank device")
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        if buf and count + p.numel() > bucket_elements:
            reduce_bucket()
            buf, count = [], 0
        buf.append(p)
        count += p.numel()
    if buf:
        reduce_bucket()


def sum_sparse(gradient, table):
    """All-gather sparse (row, FP32 gradient), then globally coalesce once."""
    device = table.device
    if gradient is None:
        ids = torch.empty(0, dtype=torch.int64, device=device)
        values = table.new_empty((0, table.size(1)))
    else:
        gradient = gradient.coalesce()
        ids, values = gradient.indices()[0], gradient.values()
    size = torch.tensor([ids.numel()], device=device, dtype=torch.int64)
    world = dist.get_world_size()
    lengths = torch.empty(world, dtype=torch.int64, device=device)
    dist.all_gather_into_tensor(lengths, size)
    lengths = lengths.tolist()
    pad_size = max(lengths)
    if not pad_size:
        return None
    padded_ids = torch.zeros(pad_size, device=device, dtype=torch.int64)
    padded_values = table.new_zeros((pad_size, table.size(1)))
    padded_ids[:ids.numel()] = ids
    padded_values[:ids.numel()] = values
    all_ids = padded_ids.new_empty(world * pad_size)
    all_values = padded_values.new_empty((world * pad_size, table.size(1)))
    dist.all_gather_into_tensor(all_ids, padded_ids)
    dist.all_gather_into_tensor(all_values, padded_values)
    # Host lengths are already known. Slicing avoids two mask.nonzero()
    # device synchronizations and preserves rank-major order for coalescing.
    def compact(tensor):
        if min(lengths) == pad_size:
            return tensor
        return torch.cat([block[:n] for block, n in zip(tensor.split(pad_size), lengths)])

    return torch.sparse_coo_tensor(compact(all_ids)[None], compact(all_values),
                                   table.shape, device=device).coalesce()


def ranked_step(model, dense, sparse, params, batch, micro, step, device, rank, world, reducer=None):
    """Apply one global update. Every local rank sees the same read-only host rows.

    Count targets once before microbatching. DDP uses SUM since each local
    numerator is already scaled by the global denominator. Coalesce sparse
    rows across ranks before clipping or advancing any optimizer clocks.
    """
    if micro < 1 or world < 1 or not 0 <= rank < world or step < 1:
        raise ValueError("invalid step, microbatch or rank")
    if world > 1 and len(batch) % (micro * world):
        raise ValueError("fixed global batch must divide evenly across ranks")
    if world == 1 and reducer is not None:
        raise ValueError("a local update must not use DDP")
    count = int(batch[:, 4].sum())
    if not count:
        return None

    # A reducer forward must be paired with a backward on every rank.
    # Decide from the whole host batch before entering any collectives.
    fast = reducer is not None and batch[:, 4].reshape(len(batch) // micro, -1).any(1).all()
    forward = reducer if fast else model
    model.zero_grad(set_to_none=True)
    loads = torch.zeros_like(model.route_ema, dtype=torch.int64)
    ce_total = torch.zeros((), device=device)
    stride = micro * world
    for first in range(rank * micro, len(batch), stride):
        chunk = batch[first:first + micro]
        if not chunk[:, 4].any():
            continue
        x, y, seg, pos, mask = torch.as_tensor(chunk, device=device, dtype=torch.long).unbind(1)
        # no_sync covers both forward and backward. The final microbatch
        # reduces the accumulated dense gradients in the background.
        accumulation = fast and first + stride < len(batch)
        with reducer.no_sync() if accumulation else nullcontext():
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits, route = forward(x, seg, pos)
            losses = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none")
            ce = (losses * mask.flatten()).sum()
            (ce / count).backward()
        ce_total.add_(ce.detach())
        loads.add_(route)

    table = model.engram.rows.weight
    grad = table.grad
    if world > 1:
        if not fast:
            sum_dense(params, device)
        grad = sum_sparse(grad, table)
        dist.all_reduce(loads)
        dist.all_reduce(ce_total)
    elif grad is not None:
        grad = grad.coalesce()
    grads = [p.grad for p in params if p.grad is not None]
    norm_squared = [g.float().norm().square() for g in grads]
    if grad is not None:
        norm_squared.append(grad.values().float().norm().square())
    loss, norm = torch.stack((ce_total / count, torch.stack(norm_squared).sum().sqrt())).tolist()
    if not np.isfinite([loss, norm]).all():
        raise FloatingPointError(f"nonfinite update {step}")
    coefficient = min(1.0, 1.0 / max(norm, 1e-6))
    lr = .0003 * min(step / 256, 1)
    torch._foreach_mul_(grads, coefficient)
    for group in dense.param_groups:
        group["lr"] = lr
    dense.step()
    if grad is not None:
        sparse.update(grad, coefficient, lr)
    model.balance(loads)
    return {"loss": loss, "grad_norm": norm, "lr": lr, "valid_targets": count,
            "live_inputs": int((batch[:, 2] >= 0).sum()),
            "routed_slots_by_site": loads.sum(1).tolist()}


class DenseForward(torch.nn.Module):
    """Only dense leaves enter DDP. Original R1 retains checkpoint ownership."""
    def __init__(self, model, params):
        super().__init__()
        sparse = model.engram.rows.weight
        expected = {id(p) for p in model.parameters() if p is not sparse}
        if len(params) != len(expected) or {id(p) for p in params} != expected:
            raise ValueError("dense ownership mismatch")
        self.leaves = torch.nn.ParameterList(params)
        object.__setattr__(self, "_r1", model)

    def forward(self, *args):
        return self._r1(*args)


def sum_hook(state, bucket):
    # Each local CE was already divided by the global supervised count.
    state[0] += 1
    work = dist.all_reduce(bucket.buffer(), op=dist.ReduceOp.SUM, async_op=True)
    return work.get_future().then(lambda result: result.value()[0])


def make_reducer(model, params, bucket_mb=25):
    wrapper = torch.nn.parallel.DistributedDataParallel(
        DenseForward(model, params),
        gradient_as_bucket_view=True, bucket_cap_mb=bucket_mb)
    wrapper.sum_calls = [0]
    wrapper.register_comm_hook(wrapper.sum_calls, sum_hook)
    return wrapper
