#!/usr/bin/env python3
"""HF-backed executor for the B2-50 teacher-cache request bodies: any Qwen3.5-family teacher on a GPU host.

Consumes the SAME request bodies, chunk entries, projection map (P1 shared-specials-v1) and chunk layout as the Mac MTPLX variant
(cache_writer_20261023, ledger 7942a09b), so the CPU tool t64_cache_tool.py `verify` / `sentinel` / `assemble` work unchanged.
Per sample: B=1 prefill over the request's prompt_ids (teacher input ids are Qwen3.5-family-identical: vocab, merges and
pre-tokenizer match; no prompt holds an added-token id), logits only at the request's logit_rows (float32), FULL-vocab softmax,
many-to-one scatter into the 8192 student bins through P1, top-32 conditional on the projectable mass, tail = max(0, 1 - sum).
The projection runs in float64 on the device; every verify_stride-th row is recomputed by an independent NumPy path (bincount,
lexsort) from the same float32 logits and the request aborts, writing nothing, on any disagreement. A chunk is written atomically
(npz, fsync, replace) and its meta file last; a complete chunk is never overwritten. No retry loop: failure = stop and report.
Python because PyTorch/transformers is the work; nothing here is reusable in Go or Rust.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

TOPK = 32
VALUE_TOL = 4.2e-7
MASS_RTOL = 1e-6
SAMPLE_RE = re.compile(r"^(\d+):(\d+)$")
PROTOCOL = "window-reset-v1_diagnostic-approved"


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


class Projector:
    """P1 map (teacher id -> student id, -1 = excluded) applied to full-vocab softmax rows."""

    def __init__(self, projection: np.ndarray, student_vocab: int, device: str):
        self.proj = np.asarray(projection)
        self.vs = int(student_vocab)
        self.keep_np = np.flatnonzero(self.proj >= 0)
        self.dest_np = self.proj[self.keep_np].astype(np.int64)
        # MPS has no float64: the float64 projection then runs on the CPU (same math, logits slices are moved per sub-batch).
        self.pdev = "cpu" if str(device).startswith("mps") else device
        self.keep = torch.as_tensor(self.keep_np, dtype=torch.long, device=self.pdev)
        self.dest = torch.as_tensor(self.dest_np, dtype=torch.long, device=self.pdev)
        self.width = int(len(self.proj))

    @torch.no_grad()
    def rows(self, logits: torch.Tensor, sub: int = 48):
        """logits [R, V] float32 -> (ids [R,32] int64, cond [R,32] float64, mass [R] float64); value descending, lowest id first on ties."""
        if logits.shape[-1] != self.width:
            raise ValueError(f"logit width {logits.shape[-1]} != projection width {self.width}")
        ids_o, val_o, mass_o = [], [], []
        for i in range(0, logits.shape[0], sub):
            p = torch.softmax(logits[i:i + sub].to(self.pdev).double(), dim=-1)
            target = torch.zeros((p.shape[0], self.vs), dtype=torch.float64, device=p.device)
            target.index_add_(1, self.dest, p[:, self.keep])
            mass = target.sum(-1)
            vals, ids = torch.sort(target, dim=-1, descending=True, stable=True)
            ids_o.append(ids[:, :TOPK].cpu()); val_o.append((vals[:, :TOPK] / mass[:, None]).cpu()); mass_o.append(mass.cpu())
        return torch.cat(ids_o).numpy(), torch.cat(val_o).numpy(), torch.cat(mass_o).numpy()

    def reference_row(self, logits_row_f32: np.ndarray):
        """Independent NumPy float64 path (own logsumexp, bincount, lexsort) used for the stride check."""
        z = np.asarray(logits_row_f32, dtype=np.float32).astype(np.float64)
        zmax = float(z.max())
        lse = zmax + math.log(float(np.exp(z - zmax).sum()))
        p = np.exp(z - lse)
        target = np.bincount(self.dest_np, weights=p[self.keep_np], minlength=self.vs)
        m = float(target.sum())
        order = np.lexsort((np.arange(self.vs), -target))[:TOPK]
        return order, target[order] / m, m, target / m


class ChunkCollector:
    def __init__(self, entry: dict, projector: Projector):
        self.entry, self.pj = entry, projector
        self.stride = int(entry["verify_stride"])
        self.micro, self.b, self.s, self.row, self.ids, self.vals, self.mass, self.tail = [], [], [], [], [], [], [], []
        self.checked = 0
        self.max_value_diff = 0.0
        self.max_mass_rel_diff = 0.0
        self.top1_mismatch = 0
        self.id_set_mismatch = 0

    def add(self, sample_id, logit_row, student_pos, ids, cond, mass, logits_row_f32):
        mi, bi = (int(v) for v in SAMPLE_RE.match(sample_id).groups())
        if ids.shape != (TOPK,) or ids.min() < 0 or ids.max() >= self.pj.vs or len(set(ids.tolist())) != TOPK:
            raise ValueError("invalid top-k ids")
        total = float(cond.sum())
        if not np.all(np.isfinite(cond)) or np.any(cond < 0) or np.any(np.diff(cond) > 1e-12) or total > 1.0 + 1e-5 \
                or not (1e-8 < mass <= 1.0001):
            raise ValueError("invalid top-k values or projectable mass")
        self.micro.append(mi); self.b.append(bi); self.s.append(int(student_pos)); self.row.append(int(logit_row))
        self.ids.append(ids.astype(np.uint16)); self.vals.append(cond.astype(np.float32))
        self.mass.append(np.float32(mass)); self.tail.append(np.float32(max(0.0, 1.0 - total)))
        if (len(self.micro) - 1) % self.stride == 0:
            self._verify_last(logits_row_f32)

    def _verify_last(self, logits_row_f32):
        order, ref_vals, ref_m, cond_all = self.pj.reference_row(logits_row_f32)
        vals, ids = self.vals[-1].astype(np.float64), self.ids[-1].astype(np.int64)
        diff = float(np.max(np.abs(vals - ref_vals)))
        mrel = abs(float(self.mass[-1]) - ref_m) / max(ref_m, 1e-30)
        self.checked += 1
        self.max_value_diff, self.max_mass_rel_diff = max(self.max_value_diff, diff), max(self.max_mass_rel_diff, mrel)
        top1_ok = ids[0] == order[0] or abs(ref_vals[0] - ref_vals[1]) <= VALUE_TOL
        self.top1_mismatch += int(not top1_ok)
        edge = ref_vals[-1]
        bad_set = any(abs(cond_all[i] - edge) > VALUE_TOL for i in set(ids.tolist()) ^ set(order.tolist()))
        self.id_set_mismatch += int(bad_set)
        if diff > VALUE_TOL or mrel > MASS_RTOL or not top1_ok or bad_set:
            raise ValueError(f"cache verification failed (value diff {diff:.3g}, mass rel {mrel:.3g}, top1 ok {top1_ok}, "
                             f"id-set mismatch {bad_set}); nothing written")

    def finalize(self, out_dir, request_sha, pins: dict, run: dict):
        cid = self.entry["chunk_id"]
        out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
        meta_path = out / f"{cid}.meta.json"
        if meta_path.exists():
            raise FileExistsError(f"cache chunk {cid} already complete; refusing to overwrite")
        if not self.micro:
            raise ValueError("empty cache chunk")
        arrays = dict(micro=np.asarray(self.micro, np.int32), b=np.asarray(self.b, np.int16), s=np.asarray(self.s, np.int16),
                      logit_row=np.asarray(self.row, np.int16), ids=np.stack(self.ids), vals=np.stack(self.vals),
                      mass=np.asarray(self.mass, np.float32), tail=np.asarray(self.tail, np.float32))
        tmp, final = out / f".{cid}.npz.tmp", out / f"{cid}.npz"
        with open(tmp, "wb") as fh:
            np.savez(fh, **arrays); fh.flush(); os.fsync(fh.fileno())
        os.replace(tmp, final)
        verify = dict(stride=self.stride, rows_checked=self.checked, max_abs_value_diff=self.max_value_diff,
                      max_mass_rel_diff=self.max_mass_rel_diff, top1_mismatch=self.top1_mismatch,
                      id_set_mismatch=self.id_set_mismatch, value_tol=VALUE_TOL, mass_rtol=MASS_RTOL)
        meta = dict(schema="t64-cache-chunk-v1", chunk_id=cid, kind=self.entry.get("kind", "chunk"), rows=len(self.micro),
                    micro_lo=self.entry["micro_lo"], micro_hi=self.entry["micro_hi"], request_sha256=request_sha,
                    npz_sha256=sha256_file(final), npz_bytes=final.stat().st_size, top_k=TOPK,
                    value_semantics="conditional on projectable mass, float32, descending; tail = max(0, 1 - sum(vals))",
                    row_key="micro:b from sample_id, s = student position, logit_row = teacher prompt index",
                    verify=verify, run=run, **pins)
        mtmp = out / f".{cid}.meta.json.tmp"
        with open(mtmp, "w") as fh:
            json.dump(meta, fh, indent=1, sort_keys=True); fh.write("\n"); fh.flush(); os.fsync(fh.fileno())
        os.replace(mtmp, meta_path)
        return meta


def validate_request(req: dict, spec: dict, vocab_width: int) -> None:
    if req.get("protocol") != PROTOCOL:
        raise ValueError(f"unexpected protocol {req.get('protocol')!r}")
    lim = spec["limits"]
    if len(req["samples"]) > lim["max_samples"]:
        raise ValueError("too many samples")
    rows = 0
    for s in req["samples"]:
        ids, lr, sp = s["prompt_ids"], s["logit_rows"], s["student_positions"]
        if not 1 <= len(ids) <= lim["max_prompt_tokens"] or ids[0] != spec["teacher_bos_id"]:
            raise ValueError(f"{s['sample_id']}: prompt length or BOS")
        if len(lr) != len(sp) or len(set(lr)) != len(lr) or min(lr) < 0 or max(lr) >= len(ids) or not SAMPLE_RE.match(s["sample_id"]):
            raise ValueError(f"{s['sample_id']}: logit_rows / student_positions")
        if max(ids) >= vocab_width:
            raise ValueError(f"{s['sample_id']}: id outside the logit width")
        rows += len(lr)
    if rows > lim["max_selected_rows"]:
        raise ValueError("too many selected rows")


class Fp32Head:
    """float32 output head from the captured final hidden states: bf16 model logits are rounded to ~3 significant digits
    (spacing 0.125 at |logit| 16-32), which is large noise on a distillation target. A forward hook on the output embedding
    captures its input; logits = hidden.float() @ W.float().T in vocabulary blocks (no persistent fp32 copy of W)."""

    def __init__(self, model, block: int = 32768):
        self.model, self.block, self.hidden = model, block, None
        self.handle = model.get_output_embeddings().register_forward_hook(lambda mod, inp, out: setattr(self, "hidden", inp[0].detach()))

    @torch.no_grad()
    def logits(self, n_rows: int) -> torch.Tensor:
        h = self.hidden
        if h is None or h.shape[-2] != n_rows:
            raise TypeError("output-head hook did not capture the selected rows")
        h = h.reshape(-1, h.shape[-1]).float()
        w = self.model.get_output_embeddings().weight
        return torch.cat([h @ w[i:i + self.block].float().T for i in range(0, w.shape[0], self.block)], dim=1)


@torch.no_grad()
def teacher_logits(model, ids: list[int], rows: list[int], device: str, head: Fp32Head | None = None) -> torch.Tensor:
    x = torch.tensor([ids], dtype=torch.long, device=device)
    keep = torch.tensor(rows, dtype=torch.long, device=device)
    try:
        out = model(input_ids=x, use_cache=False, logits_to_keep=keep)
        if out.logits.shape[1] != len(rows):
            raise TypeError("logits_to_keep ignored")
        return head.logits(len(rows)) if head is not None else out.logits[0].float()
    except TypeError:
        if head is not None:
            raise
        return model(input_ids=x, use_cache=False).logits[0][keep].float()


def run_request(model, req, entry, request_sha, projector, spec, out_dir, pins, device, *, head=None, limit_samples=0,
                min_tok_s=0.0, max_wall_s=0.0, log=print) -> dict:
    validate_request(req, spec, projector.width)
    col = ChunkCollector(entry, projector)
    samples = req["samples"][:limit_samples] if limit_samples else req["samples"]
    t0, tokens = time.perf_counter(), 0
    for n, s in enumerate(samples):
        rows = sorted(s["logit_rows"])
        pos = dict(zip(s["logit_rows"], s["student_positions"]))
        lg = teacher_logits(model, s["prompt_ids"], rows, device, head)
        if not torch.isfinite(lg).all():
            raise ValueError(f"{s['sample_id']}: non-finite teacher logits; nothing written")
        ids, cond, mass = projector.rows(lg)
        for k, r in enumerate(rows):
            row_np = lg[k].cpu().numpy() if len(col.micro) % col.stride == 0 else None
            col.add(s["sample_id"], r, pos[r], ids[k], cond[k], float(mass[k]), row_np)
        tokens += len(s["prompt_ids"])
        wall = time.perf_counter() - t0
        if max_wall_s and wall > max_wall_s:
            raise RuntimeError(f"chunk wall {wall:.0f}s exceeds {max_wall_s:.0f}s; nothing written")
        if min_tok_s and wall > 120 and tokens / wall < min_tok_s:
            raise RuntimeError(f"teacher scoring {tokens / wall:.0f} tok/s below stop-rule floor {min_tok_s:.0f}; nothing written")
        if (n + 1) % 200 == 0:
            log(f"  {entry['chunk_id']}: {n + 1}/{len(samples)} samples, {tokens / wall:.0f} tok/s")
    wall = time.perf_counter() - t0
    run = dict(wall_s=wall, teacher_tokens=tokens, tok_per_s=tokens / wall, samples=len(samples),
               peak_cuda_bytes=int(torch.cuda.max_memory_allocated()) if str(device).startswith("cuda") else None,
               smoke=bool(limit_samples))
    return col.finalize(out_dir, request_sha, pins, run)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--packet", required=True, help="cache_writer_20261023 dir (PLAN.json, requests/, SPEC_CANDIDATE_NOT_ADMITTED.json)")
    ap.add_argument("--projection", required=True, help="P1 map .npy (sha pinned in the spec)")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--chunk-dir", required=True)
    ap.add_argument("--label", required=True, help="teacher label recorded in every chunk's pins, e.g. qwen3.5-9b-base-68c46c4b-bf16")
    ap.add_argument("--dtype", default="bf16", choices=["fp32", "bf16", "fp16"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--quant", default="none", choices=["none", "nf4", "int8"])
    ap.add_argument("--head", default="fp32", choices=["fp32", "model"], help="fp32 = float32 output head from captured hidden states (default)")
    ap.add_argument("--sentinel", action="store_true", help="run the sentinel request (verify stride 1) and stop")
    ap.add_argument("--chunks", type=int, nargs="*", help="plan chunk numbers (default: every incomplete chunk in order)")
    ap.add_argument("--smoke", type=int, default=0, help="first N samples only, written under <chunk-dir>/smoke (never plan-complete)")
    ap.add_argument("--min-tok-s", type=float, default=0.0, help="stop rule: running teacher tok/s floor after 120 s")
    ap.add_argument("--max-chunk-wall-s", type=float, default=0.0)
    a = ap.parse_args(argv)

    packet = Path(a.packet)
    plan = json.loads((packet / "PLAN.json").read_text())
    spec_path = packet / "SPEC_CANDIDATE_NOT_ADMITTED.json"
    spec = json.loads(spec_path.read_text())
    proj_sha = sha256_file(a.projection)
    if proj_sha != spec["projection_sha256"]:
        sys.exit(f"projection sha {proj_sha} != spec {spec['projection_sha256']}")
    projector = Projector(np.load(a.projection), spec["student_vocab"], a.device)
    if projector.width != spec["teacher_vocab"]:
        sys.exit("projection width != spec teacher_vocab")
    free = shutil.disk_usage(Path(a.chunk_dir).parent if not Path(a.chunk_dir).exists() else a.chunk_dir).free
    if free < spec["cache"]["min_free_bytes"]:
        sys.exit(f"free space {free} below floor {spec['cache']['min_free_bytes']}")

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import teacher_bpb as tb
    import transformers
    model = tb.load_hf_causal_lm(a.model_dir, a.dtype, a.device, a.quant)
    pins = dict(spec_sha256=sha256_file(spec_path), projection_sha256=proj_sha, projection_policy=spec["projection_policy"],
                engine=dict(runtime="hf-transformers", transformers=transformers.__version__, torch=torch.__version__,
                            model_dir=Path(a.model_dir).name, label=a.label, dtype=a.dtype, quant=a.quant, batch=1, head=a.head,
                            projection_math="float64 softmax + index_add on device (CPU when the device is mps); NumPy float64 stride check"))

    head = Fp32Head(model) if a.head == "fp32" else None
    jobs = []
    if a.sentinel:
        sent = plan["sentinel"]
        jobs.append((packet / "requests" / sent["request"], sent["request_sha256"], spec["cache"]["chunks"][sent["request_sha256"]]))
    else:
        done = lambda cid: (Path(a.chunk_dir) / f"{cid}.meta.json").exists()
        for c in plan["chunks"]:
            if a.chunks and c["chunk"] not in a.chunks:
                continue
            entry = spec["cache"]["chunks"][c["request_sha256"]]
            if not done(entry["chunk_id"]) or a.smoke:
                jobs.append((packet / "requests" / c["request"], c["request_sha256"], entry))
    out_dir = Path(a.chunk_dir) / ("smoke" if a.smoke else "")
    for path, want_sha, entry in jobs:
        got = sha256_file(path)
        if got != want_sha:
            sys.exit(f"{path.name}: request sha {got} != plan {want_sha}")
        t = time.perf_counter()
        meta = run_request(model, json.loads(Path(path).read_text()), entry, got, projector, spec, out_dir, pins, a.device, head=head,
                           limit_samples=a.smoke, min_tok_s=a.min_tok_s, max_wall_s=a.max_chunk_wall_s)
        print(f"{entry['chunk_id']}: rows {meta['rows']} wall {time.perf_counter() - t:.0f}s {meta['run']['tok_per_s']:.0f} tok/s "
              f"verify {meta['verify']['rows_checked']} rows max diff {meta['verify']['max_abs_value_diff']:.2e}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
