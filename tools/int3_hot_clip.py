"""INT3 hot-tensor clip for D640 host-quality scoring (t-train.36, b-ecz.3).

Clamps the INT4 codes of the 47 census hot tensors (lossy 10% plan, 7aa1a866) to the INT3 range [-4, 3] while keeping
the q15 tile scales, so the QAT forward sees exactly the weights an INT3-stored copy would give the C sampler.

  python tools/int3_hot_clip.py count CKPT        # clipped values per tensor vs the census (expect 803,408)
  python tools/int3_hot_clip.py score SCORER_ARGS...   # run cond_gap_nll_b.py with the clip installed
      (needs PYTHONPATH=<repo>, SCORER=<path to cond_gap_nll_b.py>; INT3_CLIP=0 gives the plain INT4 baseline)
"""
import json
import os
import runpy
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

CENSUS = Path(__file__).resolve().parents[1] / 'codesign/binding_chain_750/ecz3_lowbit/CENSUS.json'
LO, HI = -4, 3


def hot_names():
    return json.loads(CENSUS.read_text())['summary']['lossy_hard_clipping_plans']['10_percent']['selected_tensors']


def clip_quantize(w, stats=None, tile_rows=8, tile_cols=64):
    """fake_quantize_tile_int4(scale_mode='q15') with codes clamped to [LO, HI]; scales unchanged."""
    from experiments.t64_quality.qat_scales import q15_tile_scale
    rows, cols = w.shape
    if cols % tile_cols:
        return clip_quantize(F.pad(w, (0, tile_cols - cols % tile_cols)), stats)[:, :cols]
    tiles = w.float().view(rows // tile_rows, tile_rows, cols // tile_cols, tile_cols).permute(0, 2, 1, 3)
    scales = torch.clamp(tiles.abs().amax(dim=(-2, -1), keepdim=True) / 7.0, min=1e-8)
    raw = torch.clamp(torch.round(tiles / scales), -8.0, 7.0)
    codes = raw.clamp(LO, HI)
    if stats is not None:
        stats['clipped'] = stats.get('clipped', 0) + int((codes != raw).sum())
        stats['values'] = stats.get('values', 0) + raw.numel()
    q = codes * q15_tile_scale(scales)
    return (q.detach() + (tiles - tiles.detach())).permute(0, 2, 1, 3).contiguous().view(rows, cols)


def load_model(ckpt):
    from experiments.t64_quality.t64cs_hybrid import build_model
    ck = torch.load(ckpt, map_location='cpu', weights_only=False)
    m = build_model(ck['arch_config'])
    m.load_state_dict(ck['model_state_dict'], strict=True)
    return m


def count(ckpt):
    m = load_model(ckpt)
    stats = {}
    for n in hot_names():
        clip_quantize(dict(m.named_parameters())[n].detach(), stats)
    print(json.dumps({'tensors': len(hot_names()), **stats}))
    return stats


def patch_linear():
    """The G3 scorer quantizes inside linear_batched_fp64_ste, not _qat_quantize: clamp hot weights there.
    Installed before the scorer imports it; spans (the hot parameters' memory) are filled once the model is loaded."""
    import torch.nn.functional as F
    from codesign.numerics_v1 import cuda_qat as cq
    spans = []
    stats = {'calls_hot': 0, 'calls': 0, 'clipped': 0}

    def linear(x, weight):
        cq._check_geometry(x, weight)
        ptr = weight.data_ptr()
        hot = any(a <= ptr < b for a, b in spans)
        rows, cols = weight.shape
        groups = (cols + 63) // 64
        tiles = F.pad(weight.detach(), (0, groups * 64 - cols)).reshape(rows // 8, 8, groups, 64).permute(0, 2, 1, 3)
        source = (cq._div32(tiles.abs().amax((-1, -2), keepdim=True), 7.0)).clamp_min(1e-8)
        raw = torch.round(cq._div32(tiles, source)).clamp(-8, 7)
        codes = raw.clamp(-4, 3) if hot else raw
        stats['calls'] += 1
        if hot:
            stats['calls_hot'] += 1
            stats['clipped'] += int((codes != raw).sum())
        codes = codes.permute(1, 0, 2, 3).reshape(groups, rows, 64)
        scales = torch.round(source.squeeze(-1).squeeze(-1) * 32768).clamp(1, 32767).to(torch.int64).T.repeat_interleave(8, dim=1)
        flat = x.detach().reshape(-1, cols)
        scale = cq._div32(flat.abs().amax(-1).clamp_min(1e-8), 8191.0)
        act = torch.round(flat * cq._div32(torch.ones_like(scale), scale)[:, None]).clamp(-8191, 8191)
        act = F.pad(act, (0, groups * 64 - cols)).reshape(-1, groups, 64).permute(1, 0, 2)
        dots = torch.bmm(act.to(torch.float64), codes.to(torch.float64).transpose(1, 2)).to(torch.int64)
        total = torch.div(dots * scales[:, None, :], 512, rounding_mode='floor').sum(0, dtype=torch.int64)
        exact = cq._checked_q6(total).to(torch.float32) * (scale[:, None] / 64.0)
        exact = torch.where(exact == 0, torch.zeros_like(exact), exact).reshape(*x.shape[:-1], rows)
        surrogate = F.linear(x, weight)
        return exact + (surrogate - surrogate.detach())
    cq.linear_batched_fp64_ste = linear
    import atexit
    atexit.register(lambda: print('int3 hot clip stats', stats, flush=True))
    return spans


def score(argv):
    import experiments.t64_quality.t64cs_hybrid as hy
    build = hy.build_model

    spans = patch_linear() if os.environ.get('INT3_CLIP', '1') != '0' else None

    def build_clipped(cfg):
        m = build(cfg)
        if spans is not None:
            params = dict(m.named_parameters())
            spans[:] = [(params[n].data_ptr(), params[n].data_ptr() + params[n].numel() * 4) for n in hot_names()]
            print('int3 hot clip tensors:', len(spans), flush=True)
        return m
    hy.build_model = build_clipped
    sys.argv = [os.environ['SCORER']] + argv
    runpy.run_path(os.environ['SCORER'], run_name='__main__')


if __name__ == '__main__':
    cmd, rest = sys.argv[1], sys.argv[2:]
    count(rest[0]) if cmd == 'count' else score(rest)
