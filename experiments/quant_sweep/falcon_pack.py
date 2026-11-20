#!/usr/bin/env python3
"""Byte-exact packer for the N64-decodable Falcon quant formats (W8 g32/row, W6s, W5s, W4s, W3 g32) + roundtrip check.

  falcon_pack.py QCACHE PLAN.json HEAD_FMT      -> JSON {bytes, bpw, per-format bytes, roundtrip_ok}

Layout per matrix [N,K] (K multiple of 32; planes are little-endian bit streams, row-major, whole-row aligned):
  row base   fp16 x N                      (formats with a row base: q6/sub6/row)
  group code sub6: 6 bits x N*G (bit stream) | q6: 16 bits x N*G (Q0.15 code in a u16)
  nibble plane  bits 0..3 of (code - lv_min), two weights per byte      (W4/W5/W6)
  bit plane     W5: bit 4 (1 b/weight); W6: bits 4..5 (2 b/weight)
  W3: 2-bit plane (bits 0..1) + 1-bit plane (bit 2);  W8: one byte per weight.
The tied embedding/head matrix is packed once (embedding lookup dequantizes a row of the same stream).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rsp_numerics as R  # noqa: E402

TYPES = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'in_proj', 'out_proj', 'gate_proj', 'up_proj', 'down_proj']


def _bits(vals: np.ndarray, nb: int) -> bytes:
    """vals uint array -> little-endian bit stream of nb bits each."""
    b = ((vals.reshape(-1, 1) >> np.arange(nb)) & 1).astype(np.uint8).reshape(-1)
    pad = (-len(b)) % 8
    return np.packbits(np.concatenate([b, np.zeros(pad, np.uint8)]), bitorder='little').tobytes()


def _unbits(buf: bytes, nb: int, n: int) -> np.ndarray:
    b = np.unpackbits(np.frombuffer(buf, np.uint8), bitorder='little')[:n * nb].reshape(n, nb).astype(np.int64)
    return (b << np.arange(nb)).sum(1)


PLANES = {8: [8], 6: [4, 2], 5: [4, 1], 4: [4], 3: [2, 1]}


def pack(qw: R.QWeight) -> tuple[bytes, dict]:
    f = qw.fmt
    n, k = qw.codes.shape
    nb = int(np.ceil(f.bits))
    lo = int(f.lv[0])
    u = (qw.codes.numpy().astype(np.int64) - lo).reshape(-1)
    assert u.min() >= 0 and u.max() < 2 ** nb
    parts = {}
    if qw.base is not None:
        parts['base'] = qw.base.reshape(-1).numpy().astype(np.float16).tobytes()
    if f.scale == 'row':
        parts['rowscale'] = qw.scale.reshape(-1).numpy().astype(np.float16).tobytes()
    elif f.scale == 'sub6':
        parts['gcode'] = _bits(qw.scode.reshape(-1).numpy().astype(np.int64), 6)
    elif f.scale == 'q6':
        parts['gcode'] = qw.scode.reshape(-1).numpy().astype(np.uint16).tobytes()
    else:
        raise ValueError(f.scale)
    sh = 0
    for i, w in enumerate(PLANES[nb]):
        parts[f'plane{i}'] = _bits((u >> sh) & (2 ** w - 1), w)
        sh += w
    meta = dict(fmt=f.name, n=n, k=k, lo=lo, nb=nb, sizes={a: len(b) for a, b in parts.items()})
    return b''.join(parts.values()), meta


def unpack(buf: bytes, meta: dict, fmt: R.Fmt) -> torch.Tensor:
    n, k, nb, lo = meta['n'], meta['k'], meta['nb'], meta['lo']
    gs = k if fmt.group == 'row' else int(fmt.group)
    g = k // gs
    off, parts = 0, {}
    for a, s in meta['sizes'].items():
        parts[a] = buf[off:off + s]
        off += s
    u = np.zeros(n * k, np.int64)
    sh = 0
    for i, w in enumerate(PLANES[nb]):
        u |= _unbits(parts[f'plane{i}'], w, n * k) << sh
        sh += w
    codes = torch.tensor(u + lo, dtype=torch.float64).view(n, g, gs)
    if fmt.scale == 'row':
        s = torch.tensor(np.frombuffer(parts['rowscale'], np.float16).astype(np.float64)).view(n, 1, 1)
    else:
        base = torch.tensor(np.frombuffer(parts['base'], np.float16).astype(np.float64)).view(n, 1, 1)
        if fmt.scale == 'sub6':
            c = torch.tensor(_unbits(parts['gcode'], 6, n * g), dtype=torch.float64).view(n, g, 1)
            s = base * c / 63
        else:
            c = torch.tensor(np.frombuffer(parts['gcode'], np.uint16).astype(np.float64)).view(n, g, 1)
            s = base * c / 32767
    return (codes * s).view(n, k)


def pack_model(qcache: Path, plan: dict, head: str, check: bool = True) -> dict:
    tot, by, ok = 0, {}, True

    def one(name, fmt):
        nonlocal tot, ok
        qw = torch.load(qcache / f'{fmt}.gptq.{name}.pt', weights_only=False)
        buf, meta = pack(qw)
        if check:
            ok &= bool(torch.equal(unpack(buf, meta, qw.fmt).float(), qw.dequant().float()))
        tot += len(buf)
        by[fmt] = by.get(fmt, 0) + len(buf)

    for li in range(24):
        for t in TYPES:
            sec = 'mamba' if t in ('in_proj', 'out_proj') else ('feed_forward' if t.endswith('_proj') and t in ('gate_proj', 'up_proj', 'down_proj') else 'self_attn')
            f = plan.get(f'{li}.{t}', plan.get(t, plan.get('default')))
            one(f'model.layers.{li}.{sec}.{t}', f)
    one('lm_head', head)
    return {'bytes': tot, 'bpw': tot * 8 / 90996736, 'by_fmt': by, 'roundtrip_ok': ok, 'ceiling': 59408640,
            'fits_ceiling': tot <= 59408640}


if __name__ == '__main__':
    q, p, h = sys.argv[1:4]
    print(json.dumps(pack_model(Path(q), json.loads(Path(p).read_text()), h)))
