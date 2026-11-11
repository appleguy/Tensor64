"""Select and verify a private, shared E3 v2 validation panel."""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import mmap
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.stream_documents import FAMILIES, documents


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def select(root, tokenizer, counts, modulus=10, seed=1996):
    if modulus < 1 or any(counts[f] < 1 for f in FAMILIES):
        raise ValueError("invalid panel selection")
    # Hash-rank the WHOLE family, not just the first N modulo-matching rows.
    # Shards may be sorted or clustered; an early stop biases held-out quality.
    seen = set()
    result = []
    for family in FAMILIES:
        limit = counts[family]
        heap = []  # worst (highest hash rank) on top: (-rank, sha, text)
        selected = set()
        for text in documents(root / f"train_{family}.bin", tokenizer):
            sha = digest(text)
            if sha in seen or sha in selected:
                continue
            choice = hashlib.sha256(f"{seed}:{sha}".encode("ascii")).digest()
            rank = int.from_bytes(choice[:8], "big")
            if rank % modulus:
                continue
            item = (-rank, sha, text)
            if len(heap) < limit:
                heapq.heappush(heap, item)
                selected.add(sha)
            elif item > heap[0]:
                dropped = heapq.heapreplace(heap, item)
                selected.remove(dropped[1])
                selected.add(sha)
        if len(heap) != limit:
            raise ValueError(f"not enough unique documents in {family}")
        for _, sha, text in sorted(heap, reverse=True):
            result.append({"family": family, "text": text, "sha256": sha})
        seen.update(selected)
    return result


def check_window(root, tokenizer, text, heldout):
    """Find every occurrence of one 64-token window outside excluded docs."""
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    if len(ids) < 64:
        raise ValueError("sample must have at least 64 source tokens")
    pos = (len(ids) - 64) // 2
    needle = np.asarray(ids[pos:pos + 64], dtype="<u2").tobytes()
    eos = tokenizer.token_to_id("<|endoftext|>")
    hits = 0
    for family in FAMILIES:
        path = root / f"train_{family}.bin"
        arr = np.memmap(path, dtype="<u2", mode="r")
        with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            at = mm.find(needle)
            while at >= 0:
                if at % 2 == 0:
                    index = at // 2
                    # Expand to document boundaries, in bounded blocks.
                    lo = index
                    while lo > 0:
                        first = max(0, lo - (1 << 16))
                        ends = np.flatnonzero(arr[first:lo] == eos)
                        if len(ends):
                            lo = first + int(ends[-1]) + 1
                            break
                        lo = first
                    hi = index
                    while hi < len(arr):
                        last = min(len(arr), hi + (1 << 16))
                        ends = np.flatnonzero(arr[hi:last] == eos)
                        if len(ends):
                            hi += int(ends[0])
                            break
                        hi = last
                    doc = tokenizer.decode(arr[lo:hi].astype(np.int64).tolist(), skip_special_tokens=False)
                    hits += 1
                    if digest(doc) not in heldout:
                        raise ValueError(f"64-token sample occurs in non-held-out {family} document")
                at = mm.find(needle, at + 1)
    if not hits:
        raise ValueError("sample not found in source shards")
    return hits


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--modulus", type=int, default=10)
    p.add_argument("--seed", type=int, default=1996)
    p.add_argument("--fineweb", type=int, default=2000)
    p.add_argument("--tinystories", type=int, default=1000)
    p.add_argument("--instruct", type=int, default=500)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    tokenizer = Tokenizer.from_file(str(args.data_dir / "tokenizer" / "tokenizer.json"))
    rows = select(args.data_dir, tokenizer, {f: getattr(args, f) for f in FAMILIES}, args.modulus, args.seed)
    heldout = {r["sha256"] for r in rows}
    checks = {}
    for family in FAMILIES:
        sample = next((r for r in rows if r["family"] == family and len(tokenizer.encode(r["text"], add_special_tokens=False).ids) >= 64), None)
        if sample is None:
            raise ValueError(f"no sufficiently long sample for {family}")
        checks[family] = {"document_sha256": sample["sha256"], "source_occurrences": check_window(args.data_dir, tokenizer, sample["text"], heldout)}
    with args.out.open("x", encoding="utf8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    sha = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(json.dumps({"panel_sha256": sha, "rows": len(rows), "seed": args.seed,
                      "modulus": args.modulus, "window_checks": checks}, sort_keys=True))


if __name__ == "__main__":
    main()
