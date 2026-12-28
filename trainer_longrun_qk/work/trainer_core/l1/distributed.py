"""R1 supervised-target update across two data-parallel ranks."""
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from . import recipe_flags as RF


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

@torch.compile(dynamic=True)
def masked_ce(logits, y, mask):
    # One fused kernel per pass: upcast in-register, logsumexp, gather, mask, sum (no fp32 logits copy).
    return (F.cross_entropy(logits.float(), y, reduction="none") * mask).sum()


def ranked_step(model, dense, sparse, params, batch, micro, step, device, rank, world, reducer=None, lr=None,
                *, backward=None, prompt_weight=None):
    if len(batch) % (micro * world):
        raise ValueError("fixed global batch must divide evenly across ranks")
    # In a reply study, plane 4 always marks replies and their stops. Both
    # objectives divide by this *global* count, even on prompt-only chunks.
    count = int(batch[:, 4].sum())
    rank_keys = batch.shape[1] == 6
    if rank_keys:
        # The conditional label plane never reaches the model as input.
        foil = batch[:, 5]
        if (prompt_weight != 0 or (foil < 0).any() or not ((foil > 0).sum(1) == 1).all()
                or ((foil > 0) & ((batch[:, 4] == 0) | (batch[:, 1] == foil))).any()):
            raise ValueError("Expected one competing key per reply on a supervised token")
    if prompt_weight is not None:
        if world != 1 or type(prompt_weight) is not int or prompt_weight not in (0, 1):
            raise ValueError("Reply loss requires one rank and a binary prompt weight")
        reply_total = torch.zeros((), device=device)
        live = (batch[:, 2] >= 0) & (batch[:, 0] != 0)
        prompt_count = int(live.sum()) - count
    active = live if prompt_weight else batch[:, 4]
    if not count:
        return None
    if RF.ENGRAM_HOST:
        sparse.prepare(batch)  # the global batch, so every rank loads the same rows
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
        if not active[first:first + micro].any():
            continue
        fields = torch.as_tensor(chunk, device=device, dtype=torch.long).unbind(1)
        x, y, seg, pos, mask = fields[:-1] if rank_keys else fields
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = forward(x, seg, pos)
        if len(out) == 3:
            logits, route, extra = out
        else:
            logits, route = out
            extra = ()
        if prompt_weight is None:
            ce = masked_ce(logits.flatten(0, 1), y.flatten(), mask.flatten())
        else:
            if extra:
                raise ValueError("Reply loss expects one next-token output")
            per_token = F.cross_entropy(logits.flatten(0, 1).float(), y.flatten(), reduction="none")
            reply = (per_token * mask.flatten()).sum()
            reply_total.add_(reply.detach())
            ce = reply
            if rank_keys:
                foil = fields[-1]
                row = torch.arange(len(chunk), device=device)
                at = foil.argmax(1)
                correct = logits[row, at, y[row, at]].float()
                competing = logits[row, at, foil[row, at]].float()
                ce = ce + F.softplus(competing - correct).sum()
            if prompt_weight:
                prompts = (seg >= 0) & (x != 0) & (mask == 0)
                ce = ce + (per_token * prompts.flatten()).sum()
        for logits_v in extra:
            ce = ce + RF.DS * masked_ce(logits_v.flatten(0, 1), y.flatten(), mask.flatten())
        loss = ce / count
        if backward is None:
            loss.backward()
        else:
            backward(loss)
        ce_total.add_(ce.detach())
        loads.add_(route)
    if not fast:
        if world > 1:
            sum_dense(params, device)
        else:
            for p in params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
    grad = model.engram.rows.weight.grad
    if world > 1:
        grad = sum_sparse(grad, model.engram.rows.weight)
        if loads.numel():
            dist.all_reduce(loads)
        dist.all_reduce(ce_total)
    elif grad is not None:
        grad = grad.coalesce()
    norm_squared = [n.square() for n in torch._foreach_norm([p.grad for p in params], dtype=torch.float32)]
    if grad is not None and not RF.ENGRAM_CLIP:
        norm_squared.append(grad.values().norm().square())
    loss, norm = torch.stack((ce_total / count, torch.stack(norm_squared).sum().sqrt())).tolist()
    if not np.isfinite([loss, norm]).all():
        raise FloatingPointError(f"nonfinite update {step}")
    coefficient = min(1.0, 1.0 / max(norm, 1e-6))
    if lr is None:
        lr = .0003 * min(step / 256, 1)
    elif not np.isfinite(lr) or lr < 0:
        raise ValueError("explicit learning rate must be finite and nonnegative")
    torch._foreach_mul_([p.grad for p in params], coefficient)
    for group in dense.param_groups:
        group["lr"] = lr * group.get("lr_mult", 1.0)
    dense.step()
    if grad is not None:
        sparse.update(grad, coefficient, lr, mult=RF.ENGRAM_LR)
    model.balance(loads)
    metrics = {"loss": loss, "grad_norm": norm, "lr": lr, "valid_targets": count,
               "live_inputs": int((batch[:, 2] >= 0).sum()),
               "routed_slots_by_site": loads.sum(1).tolist()}
    if prompt_weight is not None:
        metrics.update(reply_ce=(reply_total / count).item(), reply_targets=count,
                       prompt_targets=prompt_count, valid_targets=count + prompt_weight * prompt_count)
    return metrics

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
