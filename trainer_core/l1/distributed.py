"""R1 supervised-target update across two data-parallel ranks."""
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
    mask = torch.arange(pad_size, device=device)[None] < torch.tensor(lengths, device=device)[:, None]
    return torch.sparse_coo_tensor(all_ids[mask.flatten()][None], all_values[mask.flatten()],
                                   table.shape, device=device).coalesce()

def ranked_step(model, dense, sparse, params, batch, micro, step, device, rank, world, reducer=None):
    if len(batch) % (micro * world):
        raise ValueError("fixed global batch must divide evenly across ranks")
    count = int(batch[:, 4].sum())
    if not count:
        return None
    # All ranks see identical global CPU rows. Keep empty and accumulated
    # updates on the original, rank-safe synchronous reduction path.
    fast = (reducer is not None and len(batch) == micro * world
            and batch[:, 4].reshape(world, -1).any(1).all())
    forward = reducer if fast else model
    model.zero_grad(set_to_none=True)
    loads = torch.zeros_like(model.route_ema, dtype=torch.int64)
    ce_total = torch.zeros((), device=device)
    for first in range(rank * micro, len(batch), micro * world):
        chunk = batch[first:first + micro]
        if not chunk[:, 4].any():
            continue
        x, y, seg, pos, mask = torch.as_tensor(chunk, device=device, dtype=torch.long).unbind(1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, route = forward(x, seg, pos)
        ce = (F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none") * mask.flatten()).sum()
        (ce / count).backward()
        ce_total.add_(ce.detach())
        loads.add_(route)
    if not fast:
        sum_dense(params, device)
    grad = sum_sparse(model.engram.rows.weight.grad, model.engram.rows.weight)
    dist.all_reduce(loads)
    dist.all_reduce(ce_total)
    norm_squared = [p.grad.float().norm().square() for p in params]
    if grad is not None:
        norm_squared.append(grad.values().norm().square())
    loss, norm = torch.stack((ce_total / count, torch.stack(norm_squared).sum().sqrt())).tolist()
    if not np.isfinite([loss, norm]).all():
        raise FloatingPointError(f"nonfinite update {step}")
    coefficient = min(1.0, 1.0 / max(norm, 1e-6))
    lr = .0003 * min(step / 256, 1)
    torch._foreach_mul_([p.grad for p in params], coefficient)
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
