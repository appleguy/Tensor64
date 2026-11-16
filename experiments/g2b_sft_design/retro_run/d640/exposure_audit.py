"""exposure_audit.py: how much repeated data the D640 token mix holds, per source.

Streams each train_<source>.bin (uint16, EOS-separated documents) in chunks and reports docs,
tokens, exact duplicates (sha256 of the token stream), near duplicates (sha256 of the first
--prefix-tokens tokens), unique tokens, optional unique UTF-8 bytes, and the top repeated docs.
Exposure = (tokens the sampler sees from that source) / (unique tokens of that source).

Text normalization: the corpus is already tokenized, so the key for "normalized text" is the
document's token-id stream with BOS stripped. Identical text tokenizes identically, so this
catches every exact text duplicate the tokenizer can see. Unique UTF-8 bytes need the tokenizer
(--tokenizer); without it that column is null. Stdlib + numpy only; inputs are read-only.
"""
import argparse
import hashlib
import json
from array import array

import numpy as np

PREFIX_TOKENS = 64
DEFAULT_MIX = "fineweb=0.047,tinystories=0.653,instruct=0.30"
DEFAULT_SOURCES = "fineweb,tinystories,instruct"


def iter_docs(arr, eos, bos, chunk, eos_stats):
    """Yield (global_start, view) for each non-empty document in the uint16 array `arr`.

    A document may span chunk boundaries; the unfinished tail is carried into the next chunk.
    `eos_stats` accumulates the EOS count and how often an EOS is directly followed by BOS.
    """
    n = arr.shape[0]
    carry = np.empty(0, dtype=arr.dtype)
    prev_last = None
    for lo in range(0, n, chunk):
        block = np.array(arr[lo:lo + chunk])
        if bos is not None:
            eos_stats["eos_then_bos"] += int(np.count_nonzero((block[:-1] == eos) & (block[1:] == bos)))
            if prev_last == eos and block[0] == bos:
                eos_stats["eos_then_bos"] += 1
        eos_stats["eos"] += int(np.count_nonzero(block == eos))
        prev_last = block[-1]
        work = np.concatenate([carry, block]) if carry.size else block
        base = lo - carry.size
        start = 0
        for c in np.flatnonzero(work == eos).tolist():
            s = start
            if bos is not None and c > s and work[s] == bos:
                s += 1
            if c > s:
                yield base + s, work[s:c]
            start = c + 1
        carry = work[start:]
    if carry.size:
        s = 1 if (bos is not None and carry[0] == bos) else 0
        if carry.size > s:
            yield n - carry.size + s, carry[s:]


def doc_keys(doc, prefix_len):
    """Return (exact_key, near_key): 64-bit sha256 prefixes of the full doc and of its first prefix_len tokens."""
    exact = hashlib.sha256(doc.astype("<u2", copy=False).tobytes()).digest()[:8]
    near = hashlib.sha256(doc[:prefix_len].astype("<u2", copy=False).tobytes()).digest()[:8]
    return int.from_bytes(exact, "little"), int.from_bytes(near, "little")


def scan_source(path, eos, bos, chunk, prefix_len):
    """Stream one token file. Returns (memmap, per-doc arrays, eos stats)."""
    arr = np.memmap(path, dtype="<u2", mode="r")
    ex, nr, ln, st = array("Q"), array("Q"), array("I"), array("Q")
    eos_stats = {"eos": 0, "eos_then_bos": 0}
    for start, doc in iter_docs(arr, eos, bos, chunk, eos_stats):
        e, p = doc_keys(doc, prefix_len)
        ex.append(e)
        nr.append(p)
        ln.append(doc.size)
        st.append(start)
    return arr, (ex, nr, ln, st), eos_stats


def utf8_bytes(arr, starts, lens, first_idx, tokenizer_path):
    """Sum UTF-8 bytes over the first occurrence of each distinct document (needs the tokenizer)."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(tokenizer_path)
    total = 0
    for i in first_idx.tolist():
        ids = arr[starts[i]:starts[i] + lens[i]].tolist()
        total += len(tok.decode(ids).encode("utf-8"))
    return total


def analyze_source(name, arr, arrays, eos_stats, top, prefix_len, tokenizer=None):
    ex, nr, ln, st = arrays
    n = len(ex)
    if n == 0:
        raise ValueError(f"{name}: no documents found")
    exact = np.frombuffer(ex, dtype=np.uint64)
    near = np.frombuffer(nr, dtype=np.uint64)
    lens = np.frombuffer(ln, dtype=np.uint32).astype(np.int64)
    starts = np.frombuffer(st, dtype=np.uint64).astype(np.int64)

    uk, first, cnt = np.unique(exact, return_index=True, return_counts=True)
    _, near_first = np.unique(near, return_index=True)
    unique_tokens = int(lens[first].sum())
    order = np.argsort(-cnt, kind="stable")[:top]
    top_docs = [
        {
            "rank": r + 1,
            "count": int(cnt[i]),
            "tokens": int(lens[first[i]]),
            "start_token": int(starts[first[i]]),
            "sha256_prefix": format(int(uk[i]), "016x"),
            "head_ids": arr[starts[first[i]]:starts[first[i]] + min(16, lens[first[i]])].tolist(),
        }
        for r, i in enumerate(order)
        if cnt[i] > 1
    ]
    return {
        "source": name,
        "file_tokens": int(arr.shape[0]),
        "docs": n,
        "tokens": int(lens.sum()),
        "unique_docs": int(len(uk)),
        "exact_dup_docs": int(n - len(uk)),
        "distinct_repeated_texts": int(np.count_nonzero(cnt > 1)),
        "near_unique_docs": int(len(near_first)),
        "near_dup_docs": int(n - len(near_first)),
        "prefix_tokens": prefix_len,
        "unique_tokens": unique_tokens,
        "near_unique_tokens": int(lens[near_first].sum()),
        "unique_utf8_bytes": (
            utf8_bytes(arr, starts, lens, first, tokenizer) if tokenizer else None
        ),
        "eos_stats": eos_stats,
        "top_repeated": top_docs,
    }


def exposure(share, tokens_seen_total, unique_tokens, total_tokens):
    seen = share * tokens_seen_total
    return {
        "tokens_seen_source": seen,
        "exposure_unique": seen / unique_tokens,
        "exposure_raw": seen / total_tokens,
    }


def exposure_piecewise(pre_share, live_share, swap_step, step, tokens_per_step, unique_tokens, total_tokens):
    """Exposure when the source share is pre_share for steps < swap_step and live_share after."""
    pre_steps = min(step, swap_step)
    live_steps = max(0, step - swap_step)
    seen = (pre_share * pre_steps + live_share * live_steps) * tokens_per_step
    return {
        "tokens_seen_source": seen,
        "exposure_unique": seen / unique_tokens,
        "exposure_raw": seen / total_tokens,
    }


def score_exposure(name, res, mix, pre_mix, swap_step, steps, tokens_per_step):
    return {
        str(s): exposure_piecewise(
            pre_mix[name], mix[name], swap_step, s, tokens_per_step, res["unique_tokens"], res["tokens"]
        )
        for s in steps
    }


def parse_mix(text):
    return {k: float(v) for k, v in (p.split("=", 1) for p in text.split(","))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--sources", default=DEFAULT_SOURCES)
    ap.add_argument("--mix", default=DEFAULT_MIX, help="live sampler shares (run_meta.json args.mix)")
    ap.add_argument("--steps", default="42500,50000")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--eos", type=int, default=1)
    ap.add_argument("--bos", type=int, default=0, help="-1 if documents carry no BOS")
    ap.add_argument("--prefix-tokens", type=int, default=PREFIX_TOKENS)
    ap.add_argument("--chunk", type=int, default=1 << 24)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--pre-mix", default=None, help="shares before the mix swap (mix_manifest.json)")
    ap.add_argument("--swap-step", type=int, default=0, help="step at which --pre-mix gives way to --mix")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument(
        "--rescore", default=None,
        help="existing report JSON: recompute exposure from its counts, no data scan",
    )
    ap.add_argument("--out", required=True, help="output JSON path")
    args = ap.parse_args(argv)

    bos = None if args.bos < 0 else args.bos
    mix = parse_mix(args.mix)
    pre_mix = parse_mix(args.pre_mix) if args.pre_mix else mix
    steps = [int(s) for s in args.steps.split(",")]
    tokens_per_step = args.batch_size * args.seq_len * args.grad_accum

    if args.rescore:
        with open(args.rescore) as f:
            report = json.load(f)
        report.update(mix=mix, pre_mix=pre_mix, swap_step=args.swap_step, tokens_per_step=tokens_per_step)
        for name, res in report["sources"].items():
            res["exposure"] = score_exposure(name, res, mix, pre_mix, args.swap_step, steps, tokens_per_step)
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
        return report

    report = {
        "data_dir": args.data_dir,
        "tokens_per_step": tokens_per_step,
        "eos": args.eos,
        "bos": bos,
        "prefix_tokens": args.prefix_tokens,
        "mix": mix,
        "pre_mix": pre_mix,
        "swap_step": args.swap_step,
        "sources": {},
    }
    for name in args.sources.split(","):
        path = f"{args.data_dir}/train_{name}.bin"
        arr, arrays, eos_stats = scan_source(path, args.eos, bos, args.chunk, args.prefix_tokens)
        res = analyze_source(name, arr, arrays, eos_stats, args.top, args.prefix_tokens, args.tokenizer)
        res["exposure"] = score_exposure(name, res, mix, pre_mix, args.swap_step, steps, tokens_per_step)
        report["sources"][name] = res
        print(
            f"{name}: docs={res['docs']} tokens={res['tokens']} "
            f"exact_dup={res['exact_dup_docs']} near_dup={res['near_dup_docs']} "
            f"unique_tokens={res['unique_tokens']} eos_then_bos={eos_stats['eos_then_bos']}/{eos_stats['eos']}",
            flush=True,
        )
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    return report


if __name__ == "__main__":
    main()
