#!/usr/bin/env python3
"""Export cached Falcon GPTQ W8 into a distinct, sector-padded SD bank.

T64FHW01 uses the T64FHM01 header/directory/parameter layout, but has signed
int8 codes in group-major, row-major, 32-column order. Each group's code block
is followed by a group-major u32 metadata array: fp16 row base in the high
half, Q0.15 group scale in the low half (divisor 32767). The tied row-W8 head
uses its FP16 row scale as the base and a group scale of 32767. All multibyte
values are big-endian. Padding rows have zero codes and metadata.
This format is deliberately NOT readable by the existing INT4 decoder.
Only trusted, locally produced torch cache files may be supplied.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments/quant_sweep'))
sys.path.insert(0, str(ROOT / 'experiments/open_checkpoints'))
import rsp_numerics  # noqa: F401,E402  required to unpickle the trusted cache
from export_falcon_h1_g64 import (  # noqa: E402
    DIR_ENTRY, EMBED_SLAB_ROWS, HEADER_BYTES, LAYER_MATS, MAX_PROMPT_TOKENS,
    SLAB_ROWS_MAX, build_prompts,
)
from export_smol_full_g64 import align, build_token_table  # noqa: E402
from build_falcon_sd_pack import RESERVED, SECTOR, sha256  # noqa: E402

START_LBA = 10_000_000
INT4_EXTENT = (9_400_000, 9_400_000 + 101_768 - 1)
GROUP = 32


def load_matrix(path: Path, head: bool):
    q = torch.load(path, map_location='cpu', weights_only=False)
    expected = 'w8_lpv_row' if head else 'w8_g32'
    if q.fmt.name != expected or q.gs != (q.codes.shape[1] if head else GROUP):
        raise ValueError(f'{path}: unexpected quantization format')
    codes = q.codes.numpy()
    if not np.isfinite(codes).all() or np.any(codes < -127) or np.any(codes > 127) or np.any(codes != np.rint(codes)):
        raise ValueError(f'{path}: invalid codes')
    codes = codes.astype(np.int8)
    rows, cols = codes.shape
    if cols % GROUP:
        raise ValueError(f'{path}: invalid column count')
    groups = cols // GROUP
    if head:
        base = q.scale.numpy().reshape(rows, 1)
        scode = np.full((rows, groups), 32767, dtype=np.uint16)
    else:
        base = q.base.numpy().reshape(rows, 1)
        scode_f = q.scode.numpy().reshape(rows, groups)
        if np.any(scode_f < 1) or np.any(scode_f > 32767) or np.any(scode_f != np.rint(scode_f)):
            raise ValueError(f'{path}: invalid group scale')
        scode = scode_f.astype(np.uint16)
    base16 = base.astype(np.float16)
    if not np.isfinite(base16).all() or np.any(base16 <= 0) or not np.array_equal(base16.astype(np.float64), base):
        raise ValueError(f'{path}: row scale is not a positive FP16 value')
    return codes, base16.view(np.uint16), scode


def write_matrix(dst, path: Path, head: bool):
    codes, base, scode = load_matrix(path, head)
    true_rows, cols = codes.shape
    rows = align(true_rows, 32)
    groups = cols // GROUP
    if rows != true_rows:
        codes = np.pad(codes, ((0, rows - true_rows), (0, 0)))
        base = np.pad(base, ((0, rows - true_rows), (0, 0)))
        scode = np.pad(scode, ((0, rows - true_rows), (0, 0)))
    slab = EMBED_SLAB_ROWS if rows > SLAB_ROWS_MAX else rows
    if rows % slab:
        raise ValueError(f'{path}: invalid slab geometry')
    offset = align(dst.tell(), 16)
    dst.seek(offset)
    code_bytes = slab * cols
    slab_bytes = code_bytes + groups * slab * 4
    for start in range(0, rows, slab):
        end = start + slab
        dst.write(codes[start:end].reshape(slab, groups, GROUP).transpose(1, 0, 2).tobytes())
        meta = (base[start:end].astype(np.uint32) << 16) | scode[start:end].astype(np.uint32)
        dst.write(meta.T.astype('>u4').tobytes())
    return (rows, cols, slab, rows // slab, offset, slab_bytes, code_bytes, true_rows)


def parameters(model: Path) -> bytes:
    chunks = []
    with safe_open(model / 'model.safetensors', framework='pt', device='cpu') as src:
        def put(name, transform=None):
            a = src.get_tensor(name).float().numpy()
            if transform:
                a = transform(a)
            chunks.append(np.asarray(a, dtype='>f4').tobytes())
        for layer in range(24):
            p = f'model.layers.{layer}.'
            put(p + 'input_layernorm.weight')
            put(p + 'pre_ff_layernorm.weight')
            put(p + 'mamba.conv1d.weight', lambda a: a[:, 0, :])
            put(p + 'mamba.conv1d.bias')
            put(p + 'mamba.dt_bias')
            put(p + 'mamba.A_log', lambda a: -np.exp(a))
            put(p + 'mamba.D')
        put('model.final_layernorm.weight')
    data = b''.join(chunks)
    if len(data) != (24 * 5576 + 512) * 4:
        raise ValueError('unexpected Falcon parameter dimensions')
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', type=Path, required=True)
    ap.add_argument('--cache', type=Path, required=True)
    ap.add_argument('--bank', type=Path, required=True)
    ap.add_argument('--manifest', type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(4)
    cfg = json.loads((args.model / 'config.json').read_text())
    if (cfg['vocab_size'], cfg['hidden_size'], cfg['num_hidden_layers']) != (32768, 512, 24):
        raise ValueError('unexpected model dimensions')
    names = ['lm_head'] + [f'model.layers.{layer}.{name}' for layer in range(24) for name in LAYER_MATS]
    files = [args.cache / f"{'w8_lpv_row' if n == 'lm_head' else 'w8_g32'}.gptq.{n}.pt" for n in names]
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError(f'missing GPTQ cache entries: {missing}')
    if args.bank.exists() or args.manifest.exists():
        raise FileExistsError('refusing to overwrite bank or manifest')
    params = parameters(args.model)
    tokens = build_token_table(args.model / 'tokenizer.json', cfg['vocab_size'])
    prompts, prompt_meta = build_prompts(args.model)
    dir_off = HEADER_BYTES
    params_off = align(dir_off + len(names) * DIR_ENTRY)
    tok_off = align(params_off + len(params))
    prompt_off = align(tok_off + len(tokens))
    data_off = align(prompt_off + len(prompts))
    args.bank.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.bank.parent, delete=False) as dst:
        tmp = Path(dst.name)
        try:
            dst.seek(data_off)
            entries = [write_matrix(dst, p, i == 0) for i, p in enumerate(files)]
            total = dst.tell()
            sectors = (total + SECTOR - 1) // SECTOR
            last = START_LBA + sectors - 1
            if any(START_LBA <= hi and lo <= last for lo, hi in (*RESERVED, INT4_EXTENT)):
                raise ValueError('W8 SD extent overlaps a reserved extent')
            dst.seek(dir_off)
            for entry in entries:
                dst.write(struct.pack('>8I', *entry))
            dst.seek(params_off); dst.write(params)
            dst.seek(tok_off); dst.write(tokens)
            dst.seek(prompt_off); dst.write(prompts)
            header = bytearray(HEADER_BYTES)
            header[:8] = b'T64FHW01'
            fields = [1, total, cfg['vocab_size'], cfg['hidden_size'], cfg['num_hidden_layers'],
                      cfg['intermediate_size'], cfg['num_attention_heads'], cfg['num_key_value_heads'],
                      cfg['head_dim'], GROUP, SLAB_ROWS_MAX, dir_off, len(names), params_off, tok_off,
                      len(tokens), prompt_off, len(prompt_meta), 11, 228, MAX_PROMPT_TOKENS,
                      cfg['mamba_d_ssm'], cfg['mamba_n_heads'], cfg['mamba_d_head'],
                      cfg['mamba_d_state'], cfg['mamba_d_conv']]
            struct.pack_into('>26I', header, 8, *fields)
            struct.pack_into('>ff', header, 112, float(cfg['rope_theta']), float(cfg['rms_norm_eps']))
            dst.seek(0); dst.write(header)
            dst.seek(total); dst.write(bytes(sectors * SECTOR - total)); dst.flush()
            digest = sha256(tmp)
            os.replace(tmp, args.bank)
        finally:
            if tmp.exists():
                tmp.unlink()
    doc = {'schema': 't64-falcon-w8-sd-v1', 'format': 'T64FHW01',
           'bank': {'path': args.bank.name, 'bytes': sectors * SECTOR, 'sha256': digest},
           'pack_bytes': total, 'engram_layout': {'sector_bytes': SECTOR, 'start_lba': START_LBA,
           'last_lba': last, 'sectors_needed': sectors, 'sector_extents': [[START_LBA, sectors]]},
           'model_sha256': sha256(args.model / 'model.safetensors'), 'cache_files': len(files),
           'prompts': prompt_meta}
    args.manifest.write_text(json.dumps(doc, indent=2) + '\n', encoding='utf-8')
    print(f'bank={args.bank} bytes={sectors * SECTOR} sha256={digest} extent={START_LBA}..{last}', flush=True)


if __name__ == '__main__':
    main()
