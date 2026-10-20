"""Opt-in TorchScript/NNC-fused elementwise ops for the T64-CS trainer (train_t64cs.py --jit-eltwise).

No Triton / torch.compile is available on the WRX80 stack (torch 2.3.1, Python 3.12), so the fuser that ships with
TorchScript is used on the memory-bound elementwise ops that dominate the profile (RMSNorm, RoPE, SwiGLU gate).
The RMSNorm forward is bit-identical to eager; the others are within bf16/fp32 rounding. Training math is otherwise unchanged.
"""
import torch
import torch.nn.functional as F

_ENABLED = False


@torch.jit.script
def _rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    variance = x.pow(2).mean(-1, keepdim=True)
    return x * torch.rsqrt(variance + eps) * w


@torch.jit.script
def _rms_engram(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * w


@torch.jit.script
def _rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    h = q.shape[-1] // 2
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    qr = torch.cat((-q[..., h:], q[..., :h]), dim=-1)
    kr = torch.cat((-k[..., h:], k[..., :h]), dim=-1)
    return q * cos + qr * sin, k * cos + kr * sin


@torch.jit.script
def _silu_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.silu(a) * b


def enable(parts: str = "rms,rope,swiglu") -> None:
    global _ENABLED
    if _ENABLED:
        return
    parts = set(parts.split(","))
    torch._C._jit_set_texpr_fuser_enabled(True)
    torch._C._jit_override_can_fuse_on_gpu(True)
    from experiments.t64_quality import model as M, t64cs_hybrid as H, engram_v2 as E
    if "rms" in parts:
        M.RMSNorm.forward = lambda self, x: _rms(x, self.weight, self.eps)
        E._RMS.forward = lambda self, x: _rms_engram(x, self.weight, self.eps)
    if "rope" in parts:
        H.apply_rotary_pos_emb = _rope
    if "swiglu" in parts:
        def fwd(self, x, qat: bool = False):
            q = H.fake_quantize_tile_int4 if qat else (lambda w: w)
            return F.linear(_silu_mul(F.linear(x, q(self.gate_proj.weight)), F.linear(x, q(self.up_proj.weight))), q(self.down_proj.weight))
        H.SwiGLU.forward = fwd
    _ENABLED = True
