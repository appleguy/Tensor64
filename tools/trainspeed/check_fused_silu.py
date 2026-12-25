"""Optional device check for the fused compact SiLU + up-multiply kernel.

CUDA evidence (native libdevice exp and hardware BF16 rounding):
    python tools/trainspeed/check_fused_silu.py --device cuda

CPU evidence (Triton interpreter; BF16 casts and libdevice exp are emulated, so this is logic only):
    TRITON_INTERPRET=1 python tools/trainspeed/check_fused_silu.py --device cpu

Every finite BF16 input code is compared bit for bit with torch.nn.functional.silu on the same device using
unit multipliers. Actual compact indexing is then checked with varying private/shared multipliers and a
partial tile. Mismatches are reported and fail the helper; there is no tolerance.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import triton
import triton.language as tl


def _load():
    source = Path(__file__).resolve().parents[2] / "trainer_longrun_qk/work/trainer_core/l1/ragged.py"
    spec = importlib.util.spec_from_file_location("ragged", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@triton.jit
def _interp_exp(x):
    # The generic libdevice stubs do not run in the CPU interpreter.
    return tl.exp(x)


def _bits(value):
    return int(value.reshape(1).view(torch.int16).item()) & 0xFFFF


def _report(name, got, ref, inputs=None):
    diff = got.view(torch.int16) != ref.view(torch.int16)
    count = int(diff.sum().item())
    print(f"{name}: checked={got.numel()} mismatches={count}")
    if count:
        for pos in diff.nonzero()[:5]:
            row, col = int(pos[0]), int(pos[1])
            extra = f" in=0x{_bits(inputs[row, col]):04x}" if inputs is not None else ""
            print(f"  [{row},{col}]{extra} got=0x{_bits(got[row, col]):04x} ref=0x{_bits(ref[row, col]):04x}")
    return count


def _all_finite_codes(r, dev, h=256, br=8):
    codes = torch.arange(-32768, 32768, dtype=torch.int16).view(torch.bfloat16)
    finite = codes[torch.isfinite(codes)].to(dev)
    m = finite.numel() // h
    g = finite.contiguous().view(m, h)
    out = torch.empty_like(g)
    u = torch.ones((m + 1, h // 2), dtype=torch.bfloat16, device=dev)
    tok = torch.zeros((m,), dtype=torch.int32, device=dev)
    r._compact_mul[(triton.cdiv(m, br),)](out, u, tok, m, h, br, g, num_warps=4)
    ref = torch.nn.functional.silu(g)
    return _report(f"all_finite_bf16 unit_multiplier H={h} BR={br} rows={m}", out, ref, g)


def _compact_case(r, dev, h, br, n, k, seed):
    gen = torch.Generator().manual_seed(seed)
    expert = torch.randint(0, 8, (n, k), generator=gen).to(dev)
    plan, _ = r.plan(expert, 8)
    m = n * k
    private = (torch.randn((m, h // 2), generator=gen) * 0.7).bfloat16().to(dev)
    shared = (torch.randn((n, h // 2), generator=gen) * 1.3).bfloat16().to(dev)
    g = (torch.randn((m, h), generator=gen) * 2.0).bfloat16().to(dev)
    u = torch.empty((m + n, h // 2), dtype=torch.bfloat16, device=dev)
    u[:m].copy_(private)
    u[m:].copy_(shared)
    g_before, u_before = g.clone(), u.clone()
    out = torch.empty_like(g)
    r._compact_mul[(triton.cdiv(m, br),)](out, u, plan["tok"], m, h, br, g, num_warps=4)
    u_full = torch.empty((m, h), dtype=torch.bfloat16, device=dev)
    u_full[:, :h // 2] = private
    u_full[:, h // 2:] = shared[plan["tok"].long()]
    ref = (torch.nn.functional.silu(g).float() * u_full.float()).to(torch.bfloat16)
    bad = _report(f"compact_indexing H={h} BR={br} M={m} partial_tile={m % br != 0}", out, ref, g)
    untouched = (torch.equal(g.view(torch.int16), g_before.view(torch.int16))
                 and torch.equal(u.view(torch.int16), u_before.view(torch.int16)))
    print(f"  saved_g_and_u_unchanged={untouched}")
    return bad + (0 if untouched else out.numel())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    a = ap.parse_args()
    dev = torch.device("cuda", torch.cuda.current_device()) if a.device == "cuda" else torch.device("cpu")
    if dev.type == "cpu":
        if os.environ.get("TRITON_INTERPRET") != "1":
            ap.error("--device cpu requires TRITON_INTERPRET=1")
        print("device=cpu evidence=triton-interpreter (BF16 casts and libdevice exp emulated)")
    else:
        torch.cuda.set_device(dev)
        print(f"device=cuda:{dev.index} evidence=native-cuda name={torch.cuda.get_device_name(dev)}")
    r = _load()
    with contextlib.ExitStack() as stack:
        if dev.type == "cpu":
            from triton.runtime import interpreter as interp
            convert = interp._convert_float

            def cast(data, src, dst, rounding):
                if src == tl.float32 and dst == tl.bfloat16:
                    return torch.from_numpy(np.asarray(data)).bfloat16().view(torch.uint16).numpy()
                if src == tl.bfloat16 and dst == tl.float32:
                    return torch.from_numpy(np.asarray(data, dtype=np.uint16)).view(torch.bfloat16).float().numpy()
                return convert(data, src, dst, rounding)

            stack.enter_context(patch.object(interp, "_convert_float", cast))
            stack.enter_context(patch.object(r, "_ld", SimpleNamespace(exp=_interp_exp)))
        bad = _all_finite_codes(r, dev)
        bad += _compact_case(r, dev, 256, 8, 5, 7, 11)
        bad += _compact_case(r, dev, 128, 16, 3, 8, 12)
    print(f"result={'PASS' if bad == 0 else 'FAIL'} mismatches={bad}")
    raise SystemExit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
