"""T1 packed causal attention diagnostic. No weights, tokens or optimizer.

Replay one layer using random BF16 Q/K/V and an upstream derivative. Input is
a list of rows containing *lengths* of contiguous runs, split at document and
window boundaries. The dense reference follows the installed Mixtral SDPA
adapter. Both layouts are prepared outside the forward + backward timings.
"""
import argparse
import json
from pathlib import Path
from statistics import median
import time

import torch
from torch.nn import functional as F


def layout(rows, width, device):
    """Return SDPA mask, flat cumulative starts (including end) and max length."""
    if not rows or any(sum(r) != width or min(r) < 1 for r in rows):
        raise ValueError("Expected positive runs partitioning each complete row")
    lens = torch.tensor([n for r in rows for n in r], dtype=torch.int32)
    cu = F.pad(lens.cumsum(0, dtype=torch.int32), (1, 0)).to(device)
    mask = None
    if len(lens) != len(rows):
        idx = torch.arange(width, device=device)
        seq = torch.repeat_interleave(torch.arange(len(lens)), lens).to(device).view(-1, width)
        same = seq[:, :, None] == seq[:, None, :]
        mask = (same & (idx[:, None] >= idx[None, :])).unsqueeze(1)
    return mask, cu, int(lens.max())


def sdpa(q, k, v, plan):
    """Sequence major, independent causal rows when there are no inner resets."""
    mask = plan[0]
    q, k, v = (x.transpose(1, 2) for x in (q, k, v))
    if mask is not None:
        repeat = q.size(1) // k.size(1)
        k, v = (x[:, :, None].expand(-1, -1, repeat, -1, -1).flatten(1, 2) for x in (k, v))
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                         is_causal=mask is None, enable_gqa=mask is None)
    return out.transpose(1, 2).contiguous()


def varlen(q, k, v, plan):
    from torch.nn.attention.varlen import varlen_attn

    _, cu, longest = plan
    out = varlen_attn(q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1),
                      cu, cu, longest, longest, window_size=(-1, 0), enable_gqa=True)
    return out.view_as(q)


def trial(fn, inputs, grad, plan):
    out = fn(*inputs, plan)
    return (out.detach(), *torch.autograd.grad(out, inputs, grad))


def compare(rows, repeats=5):
    if len(rows) != 128 or repeats < 1:
        raise ValueError("Need one 128-row update and at least one trial")
    torch.manual_seed(20261227)
    device = "cuda"
    inputs = tuple(torch.randn(4, 2048, heads, 64, dtype=torch.bfloat16, device=device,
                               requires_grad=True) for heads in (12, 4, 4))
    grad = torch.randn_like(inputs[0])
    functions = (sdpa, varlen)
    times = {f.__name__: [] for f in functions}
    errors = []
    strict = []
    # Warm the two dispatch paths before taking any measurements.
    for group in ([[2048]] * 4, [[1, 2047], [1536, 512], [2048], [1024, 1024]]):
        plan = layout(group, 2048, device)
        for fn in functions:
            trial(fn, inputs, grad, plan)
            # Perturb the output derivative at one position. Earlier documents,
            # future positions and other rows must have exactly zero dV.
            signal = torch.zeros_like(grad)
            signal[1, 1600] = 1
            dv = trial(fn, inputs, signal, plan)[-1]
            start = 1536 if len(group[1]) > 1 else 0
            if not dv[1, start:1601].any():
                raise RuntimeError("No gradient to visible values")
            dv[1, start:1601].zero_()
            if dv.any():
                raise RuntimeError("Gradient crossed the causal or document boundary")
    for i in range(0, len(rows), 4):
        group = rows[i:i + 4]
        plan = layout(group, 2048, device)
        ref, new = (trial(fn, inputs, grad, plan) for fn in functions)
        norms = []
        for a, b in zip(ref, new, strict=True):
            norms.append(torch.linalg.vector_norm(a.float() - b.float()) / torch.linalg.vector_norm(a.float()))
        errors.append(torch.stack(norms).tolist())
        del ref, new
        strict.append(plan[0] is None)
        for j in range(repeats):
            for fn in functions[::1 if (j + i // 4) % 2 == 0 else -1]:
                torch.cuda.synchronize()
                t = time.perf_counter()
                trial(fn, inputs, grad, plan)
                torch.cuda.synchronize()
                times[fn.__name__].append(time.perf_counter() - t)
    totals = {k: sum(median(v[i:i+repeats]) for i in range(0, len(v), repeats))
              for k, v in times.items()}
    return dict(torch=str(torch.__version__), device=torch.cuda.get_device_name(),
                capability=torch.cuda.get_device_capability(), targets=128*2048, layers=1,
                segments=sum(map(len, rows)), groups=32, unsegmented_groups=sum(strict),
                seconds=totals, reduction=1-totals["varlen"]/totals["sdpa"],
                worst_relative_l2=dict(zip(("output", "dq", "dk", "dv"), map(max, zip(*errors)))),
                trials=times, errors=errors, repeats=repeats, isolated_dv=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lengths", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(json.loads(args.lengths.read_text())["rows"]), allow_nan=False))
