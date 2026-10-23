#!/usr/bin/env python3
"""Teacher bake-off scorer: aggregates for one HF causal LM on the fixed held-out windows.

MEASURED (per model): bits/byte (total bits / ORIGINAL UTF-8 bytes, never a mean of per-doc BPB), mean token entropy
(nats), RAW full-vocab top-32 / top-64 probability mass (mean and median, overall and by position group 0-2, 3-15, 16+;
position 0 = the prediction made after BOS), scoring speed (model forward over padded batches, warm-up excluded, device
synchronized, tokens = real non-pad tokens fed), peak memory (CUDA max allocated, else process peak RSS).
NOT measured: P1-projected / boundary-aligned mass (the B2-50 quantity); `--projection` is a TODO and exits. Raw mass ranks
teachers, it does not replace a pre-registration. Numbers of a third-party quantized runtime (Flash-Next on the Mac MTPLX
host) are comparable only if scored on the same windows with the same BOS + canonical-ids contract.
Tokenization = BOS + tokenizer.json ids of the window text (as teacher_bpb.py). Output JSON holds aggregates only, no text.
`--dump-topk K PATH` additionally writes an npz of per-position teacher top-K ids and log-probs (full-vocab softmax, before
any projection) for the tokenizer-marginalisation fixture; it is computed from the same log-probs and cannot change BPB.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import teacher_bpb as tb  # noqa: E402
from tt_common import load_tokenizer, read_jsonl_texts, sha256_file  # noqa: E402

LN2 = math.log(2.0)
GROUPS = (("pos0-2", 0, 3), ("pos3-15", 3, 16), ("pos16+", 16, 10 ** 9))


def _sync(device: str) -> None:
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def _peak_memory(device: str) -> dict:
    if str(device).startswith("cuda"):
        return {"kind": "cuda_max_memory_allocated", "bytes": int(torch.cuda.max_memory_allocated())}
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {"kind": "process_peak_rss", "bytes": int(r if sys.platform == "darwin" else r * 1024)}


def _summ(x: np.ndarray) -> dict:
    return {"n": int(x.size), "mean": float(x.mean()) if x.size else None,
            "median": float(np.median(x)) if x.size else None}


@torch.no_grad()
def score(model, tok, windows: list[str], bos_id: int, device: str = "cpu", batch_size: int = 1, topk_dump: int = 0):
    """Return (per-position arrays, timing). Window order in the arrays is the input order."""
    seqs = [tb._window_ids(tok, w, bos_id) for w in windows]
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    per = [None] * len(seqs)
    fwd_s, fed, first = 0.0, 0, True
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        L = max(len(seqs[i]) for i in idx)
        ids = torch.zeros(len(idx), L, dtype=torch.long)
        mask = torch.zeros(len(idx), L, dtype=torch.long)
        for r, i in enumerate(idx):
            ids[r, :len(seqs[i])] = torch.tensor(seqs[i])
            mask[r, :len(seqs[i])] = 1
        ids, mask = ids.to(device), mask.to(device)
        if first:  # warm-up forward, untimed (compile / allocator / kernel selection)
            model(input_ids=ids, attention_mask=mask)
            _sync(device)
            first = False
        _sync(device)
        t0 = time.perf_counter()
        logits = model(input_ids=ids, attention_mask=mask).logits
        _sync(device)
        fwd_s += time.perf_counter() - t0
        fed += int(mask.sum().item())
        for r, i in enumerate(idx):
            n = len(seqs[i])
            lg = logits[r, :n - 1].float()
            lp = torch.log_softmax(lg, dim=-1)
            tgt = ids[r, 1:n]
            nll = -lp.gather(1, tgt[:, None])[:, 0]
            p = lp.exp()
            ent = -(p * lp).sum(-1)
            k = min(64, p.shape[-1])
            tv, ti = torch.topk(p, k, dim=-1)
            rec = {"nll": nll.cpu().numpy().astype(np.float64), "ent": ent.cpu().numpy().astype(np.float64),
                   "m32": tv[:, :min(32, k)].sum(-1).cpu().numpy().astype(np.float64),
                   "m64": tv.sum(-1).cpu().numpy().astype(np.float64)}
            if topk_dump:
                kk = min(topk_dump, p.shape[-1])
                lv, li = torch.topk(lp, kk, dim=-1)
                rec["ids"], rec["lp"] = li.cpu().numpy().astype(np.int32), lv.cpu().numpy().astype(np.float32)
            per[i] = rec
    return per, {"forward_seconds": fwd_s, "tokens_fed": fed}


def aggregate(per: list[dict], windows: list[str]) -> dict:
    nbytes = sum(len(w.encode("utf-8")) for w in windows)
    nll = np.concatenate([r["nll"] for r in per])
    ent = np.concatenate([r["ent"] for r in per])
    m32 = np.concatenate([r["m32"] for r in per])
    m64 = np.concatenate([r["m64"] for r in per])
    pos = np.concatenate([np.arange(len(r["nll"])) for r in per])
    out = {"bytes_scored": nbytes, "windows": len(windows), "scored_tokens": int(nll.size),
           "total_bits": float(nll.sum() / LN2), "bits_per_byte": float(nll.sum() / LN2 / nbytes),
           "entropy_nats": _summ(ent), "raw_top32_mass": _summ(m32), "raw_top64_mass": _summ(m64), "by_position_group": {}}
    for name, lo, hi in GROUPS:
        sel = (pos >= lo) & (pos < hi)
        out["by_position_group"][name] = {"top32": _summ(m32[sel]), "top64": _summ(m64[sel]), "entropy_nats": _summ(ent[sel])}
    assert sum(g["top32"]["n"] for g in out["by_position_group"].values()) == out["scored_tokens"]
    # Per-window rows (hash + counts only, no text): every teacher scores the same windows in the same order, so
    # rows pair across models and a bootstrap over windows gives the error bar on a bits/byte gap.
    out["per_window"] = [{"sha16": hashlib.sha256(w.encode("utf-8")).hexdigest()[:16], "bytes": len(w.encode("utf-8")),
                          "tokens": int(r["nll"].size), "bits": float(r["nll"].sum() / LN2),
                          "top32_mean": float(r["m32"].mean()) if r["m32"].size else None}
                         for w, r in zip(windows, per)]
    assert abs(sum(p["bits"] for p in out["per_window"]) - out["total_bits"]) < 1e-6 * max(1.0, out["total_bits"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model-dir", required=True, help="local HF snapshot dir")
    ap.add_argument("--revision-hash", required=True, help="recorded verbatim (HF commit sha of the snapshot)")
    ap.add_argument("--quant-note", default="", help="free text, e.g. 'bf16 weights' or 'GGUF Q4_K_M via ...'")
    ap.add_argument("--tokenizer", help="tokenizer.json (default <model-dir>/tokenizer.json)")
    ap.add_argument("--set", action="append", required=True, help="jsonl with a 'text' field (repeatable)")
    ap.add_argument("--bos-token", default="<|endoftext|>")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="bf16", choices=["fp32", "bf16", "fp16"])
    ap.add_argument("--quant", default="none", choices=["none", "nf4", "int8"], help="bitsandbytes weight quantization (CUDA)")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--max-docs", type=int, default=0)
    ap.add_argument("--dump-topk", nargs=2, metavar=("K", "PATH"), help="write per-position top-K ids/log-probs npz")
    ap.add_argument("--projection", help="TODO: P1-projected mass is not implemented")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.projection:
        sys.exit("--projection is a TODO: projected/aligned mass needs the kd_cache_v1 SubsetMap path; not implemented here")
    tokpath = a.tokenizer or Path(a.model_dir) / "tokenizer.json"
    tok = load_tokenizer(tokpath)
    bos = tok.token_to_id(a.bos_token)
    assert bos is not None, f"{a.bos_token} not in tokenizer"
    windows, input_shas = [], {}
    for sp in a.set:
        docs = read_jsonl_texts(sp)
        if a.max_docs:
            docs = docs[:a.max_docs]
        for d in docs:
            ws = tb.byte_windows(d, 1024)
            assert "".join(ws) == d
            windows += ws
        input_shas[Path(sp).name] = sha256_file(sp)
    model = tb.load_hf_causal_lm(a.model_dir, a.dtype, a.device, a.quant)
    if str(a.device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    k = int(a.dump_topk[0]) if a.dump_topk else 0
    per, timing = score(model, tok, windows, bos, a.device, a.batch_size, k)
    res = aggregate(per, windows)
    assert res["bytes_scored"] == sum(len(w.encode("utf-8")) for w in windows)
    res.update(model_dir=a.model_dir, revision_hash=a.revision_hash, dtype=a.dtype, quant=a.quant, quant_note=a.quant_note,
               device=a.device, batch_size=a.batch_size, tokenizer_sha256=sha256_file(tokpath), bos_token=a.bos_token,
               input_sha256=input_shas, forward_seconds=timing["forward_seconds"], tokens_fed=timing["tokens_fed"],
               prefill_logit_tokens_per_s=timing["tokens_fed"] / max(timing["forward_seconds"], 1e-9),
               peak_memory=_peak_memory(a.device), torch=torch.__version__)
    try:
        import transformers
        res["transformers"] = transformers.__version__
    except Exception:  # noqa: BLE001 - version is informational only
        res["transformers"] = "unavailable"
    Path(a.out).write_text(json.dumps(res, indent=1))
    if k:
        np.savez_compressed(a.dump_topk[1],
                            window=np.concatenate([np.full(len(r["nll"]), i, np.int32) for i, r in enumerate(per)]),
                            pos=np.concatenate([np.arange(len(r["nll"]), dtype=np.int32) for r in per]),
                            ids=np.concatenate([r["ids"] for r in per]), logprobs=np.concatenate([r["lp"] for r in per]))
    print(f"BPB {res['bits_per_byte']:.4f} bytes {res['bytes_scored']} tokens {res['scored_tokens']} "
          f"tok/s {res['prefill_logit_tokens_per_s']:.0f} top32 median {res['raw_top32_mass']['median']:.4f}", flush=True)


if __name__ == "__main__":
    main()
