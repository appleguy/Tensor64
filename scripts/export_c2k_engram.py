#!/usr/bin/env python3
"""Export variable-layout C2K Engram records and read them back on HOST.

The fixed CDB3 x5v6 model exporter is deliberately unchanged. The row payload
uses its sector ABI, but the manifest describes a different, variable layout.
This is not a drop-in console pack or an export of the non-Engram weights.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from experiments.t64_quality.engram_v2 import engram_v2_indices, engram_v2_layout
from experiments.t64_quality.qat_scales import fp16_row_scale


SCHEMA = "t64-c2k-engram-proxy-v1"
SECTOR = 512


def row_geometry(dim, bits):
    if bits not in (4, 8, 16) or dim < 1 or (bits == 4 and dim % 2):
        raise ValueError("Engram precision must be 4/8/16 and INT4 width must be even")
    width = dim * bits // 8 + (2 if bits < 16 else 0)
    if width > SECTOR:
        raise ValueError("Engram row does not fit a single sector")
    return width, SECTOR // width


def encode_rows(tensor, bits):
    """Nibble convention: high first, offset-binary; Q4/Q8 use a BE FP16 scale."""
    dim = tensor.shape[1]
    width, per_sector = row_geometry(dim, bits)
    a = tensor.detach().cpu().float().numpy()
    if not np.isfinite(a).all():
        raise ValueError("nonfinite Engram weights")
    if bits == 16:
        with np.errstate(over="ignore"):
            fp16 = a.astype(">f2")
        if not np.isfinite(fp16).all():
            raise ValueError("Engram FP16 overflow")
        raw = fp16.view(np.uint8).reshape(len(a), width)
    else:
        qmax = 2 ** (bits - 1) - 1
        desired = np.maximum(np.abs(a).max(axis=1), 1e-8) / qmax
        scale = fp16_row_scale(torch.from_numpy(desired)).numpy()
        if not np.isfinite(scale).all():
            raise ValueError("Engram scale overflow")
        code = np.clip(np.rint(a / scale[:, None]), -qmax - 1, qmax).astype(np.int8)
        if bits == 4:
            nib = (code + 8).astype(np.uint8)
            payload = (nib[:, ::2] << 4) | nib[:, 1::2]
        else:
            payload = code.view(np.uint8)
        raw = np.concatenate((payload, scale.astype(">f2").view(np.uint8).reshape(-1, 2)), axis=1)
    sectors = np.zeros(((len(a) + per_sector - 1) // per_sector, SECTOR), dtype=np.uint8)
    for lane in range(per_sector):
        part = raw[lane::per_sector]
        sectors[:len(part), lane * width:(lane + 1) * width] = part
    return sectors


def write_pack(state, spec, vocab, out, *, bits=None, doc_bos=0):
    orders, heads, rows = engram_v2_layout(spec, vocab)
    bits = spec.get("table_bits", 8) if bits is None else bits
    dim = spec.get("d_head", 64)
    width, per_sector = row_geometry(dim, bits)
    mem = sum(heads) * dim
    d_model = state["engram.h_norm.weight"].numel()
    aux_shapes = {"k_proj": (d_model, mem), "v_proj": (d_model, mem),
                  "h_norm": (d_model,), "k_norm": (d_model,)}
    expected = {f"engram.tables.{i}" for i in range(sum(heads))}
    if {k for k in state if k.startswith("engram.tables.")} != expected:
        raise ValueError("checkpoint table count does not match Engram layout")
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    # Keep the staging dir on the output filesystem for atomic publication.
    with TemporaryDirectory(prefix=".c2k-engram-", dir=out.parent) as tmp:
        stage = Path(tmp) / "pack"
        stage.mkdir()
        aux = {}
        with (stage / "engram_aux.bin").open("wb") as f:
            for name, shape in aux_shapes.items():
                t = state[f"engram.{name}.weight"].detach().cpu().float().numpy()
                if t.shape != shape or not np.isfinite(t).all():
                    raise ValueError(f"invalid Engram {name} shape or values")
                aux[name] = dict(offset=f.tell(), shape=list(shape), dtype="be-f32")
                f.write(t.astype(">f4").tobytes())
        records = []
        with (stage / "engram_tables.bin").open("wb") as f:
            for order, count, nrows in zip(orders, heads, rows):
                exact = order == 2 and spec.get("exact_bigram", False)
                for head in range(count):
                    index = len(records)
                    table = state[f"engram.tables.{index}"]
                    if tuple(table.shape) != (nrows, dim):
                        raise ValueError(f"Engram table {index} shape mismatch")
                    offset = f.tell()
                    chunk_rows = per_sector * 1024  # don't open a sector across chunk boundaries
                    for start in range(0, nrows, chunk_rows):
                        f.write(encode_rows(table[start:start + chunk_rows], bits).tobytes())
                    records.append(dict(order=order, head=head, rows=nrows, offset=offset,
                                        byte_length=f.tell() - offset,
                                        index="previous*vocab+current" if exact else "engram-v2-u32"))
        man = dict(schema=SCHEMA, evidence="HOST", vocab_size=vocab, sentinel=vocab, doc_bos=doc_bos,
                   orders=orders, heads=heads, rows=rows, d_head=dim, d_model=d_model,
                   seed=spec.get("seed", 0), exact_bigram=bool(spec.get("exact_bigram", False)),
                   table_bits=bits, row_bytes=width, rows_per_sector=per_sector, sector_bytes=SECTOR,
                   tables=records, aux=aux)
        (stage / "manifest.json").write_text(json.dumps(man, indent=2, sort_keys=True) + "\n")
        os.rename(stage, out)
    return man


class PackedEngramRows:
    """CPU oracle with random row lookup, without expanding tables into RAM."""
    def __init__(self, path):
        path = Path(path)
        self.man = json.loads((path / "manifest.json").read_text())
        if self.man["schema"] != SCHEMA:
            raise ValueError("unknown C2K Engram pack schema")
        self.data = np.memmap(path / "engram_tables.bin", mode="r", dtype=np.uint8)
        self.aux = np.memmap(path / "engram_aux.bin", mode="r", dtype=np.uint8)
        m = self.man
        width, lanes = row_geometry(m["d_head"], m["table_bits"])
        orders, heads, rows = engram_v2_layout(m, m["vocab_size"])
        if (m["sector_bytes"], m["row_bytes"], m["rows_per_sector"]) != (SECTOR, width, lanes):
            raise ValueError("invalid row geometry")
        end = 0
        expected = [(n, k, r) for n, h, r in zip(orders, heads, rows) for k in range(h)]
        for table, (n, k, r) in zip(m["tables"], expected, strict=True):
            size = ((r + lanes - 1) // lanes) * SECTOR
            if (table["order"], table["head"], table["rows"], table["offset"], table["byte_length"]) != (n, k, r, end, size):
                raise ValueError("invalid table geometry")
            end += size
        if end != len(self.data):
            raise ValueError("invalid table file length")

    def indices(self, input_ids, left_ctx=None):
        m = self.man
        return engram_v2_indices(input_ids, m["orders"], m["heads"], m["rows"], m["sentinel"],
                                 left_ctx, m["seed"], doc_bos=m["doc_bos"], exact_bigram=m["exact_bigram"])

    def read_rows(self, table, ids):
        m = self.man
        rec = m["tables"][table]
        width, lanes, bits = m["row_bytes"], m["rows_per_sector"], m["table_bits"]
        x = torch.as_tensor(ids, dtype=torch.long).cpu().numpy()
        if (x < 0).any() or (x >= rec["rows"]).any():
            raise IndexError("Engram row out of bounds")
        off = rec["offset"] + (x // lanes) * SECTOR + (x % lanes) * width
        raw = self.data[off[..., None] + np.arange(width)]
        if bits == 16:
            a = raw.copy().view(">f2").astype(np.float32)
        else:
            scale = raw[..., -2:].copy().view(">f2").astype(np.float32)
            if not np.isfinite(scale).all() or (scale <= 0).any():
                raise ValueError("invalid Engram row scale")
            payload = raw[..., :-2]
            if bits == 4:
                q = np.empty((*x.shape, m["d_head"]), dtype=np.int8)
                q[..., ::2], q[..., 1::2] = (payload >> 4).astype(np.int8) - 8, (payload & 15).astype(np.int8) - 8
            else:
                q = payload.view(np.int8)
            a = q.astype(np.float32) * scale
        return torch.from_numpy(a)

    def read_aux(self, name):
        item = self.man["aux"][name]
        offset, shape = item["offset"], item["shape"]
        a = self.aux[offset:offset + 4 * int(np.prod(shape))]
        return torch.from_numpy(a.view(">f4").astype(np.float32).reshape(shape))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--engram-checkpoint", type=Path, help="split trainer table checkpoint")
    parser.add_argument("--run-meta", type=Path, help="trainer run_meta.json (required for legacy checkpoint)")
    parser.add_argument("--bits", type=int, choices=(4, 8, 16))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    state = dict(checkpoint.get("model", checkpoint.get("state_dict", checkpoint)))
    meta = json.loads(args.run_meta.read_text()) if args.run_meta else None
    arch = checkpoint.get("arch")
    if arch is None and meta is None:
        parser.error("provide --run-meta when the checkpoint does not embed its architecture")
    spec = arch["engram_v2"] if arch else meta["engram_v2"]
    if meta and spec != meta["engram_v2"]:
        parser.error("run metadata and checkpoint disagree on Engram layout")
    if args.engram_checkpoint:
        split = torch.load(args.engram_checkpoint, map_location="cpu", weights_only=True, mmap=True)
        if "step" in split and split["step"] != checkpoint.get("step"):
            parser.error("the model and table checkpoints are from different steps")
        if any(k.startswith("engram.tables.") for k in state):
            parser.error("model already contains Engram tables")
        state.update({f"engram.tables.{i}": t for i, t in enumerate(split["tables"])})
    vocab = int(state["embedding.weight"].shape[0])
    if meta and vocab != meta["vocab_size"]:
        parser.error("run metadata and checkpoint disagree on vocabulary size")
    man = write_pack(state, spec, vocab, args.out, bits=args.bits)
    print(json.dumps({"out": str(args.out), "table_bits": man["table_bits"], "tables": len(man["tables"]),
                      "table_bytes": sum(t["byte_length"] for t in man["tables"])}))


if __name__ == "__main__":
    main()
