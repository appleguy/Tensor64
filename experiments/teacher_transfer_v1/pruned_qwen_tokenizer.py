#!/usr/bin/env python3
"""Pruned-Qwen tokenizers: every token is a Qwen token, so a Qwen teacher scores them exactly (no expansion).

Construction: encode a training sample with the full Qwen tokenizer, rank tokens by frequency, keep the top V
closed under BPE merge parents (all 256 byte tokens plus every parent chain of a kept token), and keep Qwen's
merge list restricted to merges whose left, right and result are all kept, in Qwen's order. Normalizer
(NFC), pre-tokenizer, post-processor and decoder are copied from Qwen unchanged.

`patch_ours` keeps our frozen vocabulary's IDs for tokens that are also Qwen tokens and replaces the others
with the best-ranked Qwen tokens not yet present (parents added as needed).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tt_common import bytes_to_unicode, special_strings, vocab_strings  # noqa: E402

SPECIALS = ["<|endoftext|>", "<|pad|>"]  # same slots 0,1 as our frozen tokenizer


def _merge_pairs(d: dict) -> list[tuple[str, str]]:
    out = []
    for m in d["model"]["merges"]:
        a, b = m.split(" ") if isinstance(m, str) else m
        out.append((a, b))
    return out


class QwenBPE:
    """Merge-structure view of a byte-level BPE tokenizer.json (producer = lowest-rank merge giving a token)."""

    def __init__(self, d: dict):
        self.d = d
        self.vocab: dict[str, int] = dict(d["model"]["vocab"])
        self.merges = _merge_pairs(d)
        self.bytes = set(bytes_to_unicode().values())
        self.producer: dict[str, tuple[int, str, str]] = {}
        for r, (a, b) in enumerate(self.merges):
            t = a + b
            if t in self.vocab and a in self.vocab and b in self.vocab and t not in self.producer:
                self.producer[t] = (r, a, b)

    def closure(self, t: str) -> set[str] | None:
        """t plus the parent chain of its lowest-rank producer; None if t cannot be produced by merges."""
        need, stack = set(), [t]
        while stack:
            x = stack.pop()
            if x in need or x in self.bytes:
                continue
            p = self.producer.get(x)
            if p is None:
                return None
            need.add(x)
            stack.extend([p[1], p[2]])
        return need


def count_tokens(tok: Tokenizer, texts) -> Counter:
    inv = {i: s for s, i in tok.get_vocab().items()}
    c: Counter = Counter()
    for t in texts:
        c.update(inv[i] for i in tok.encode(t, add_special_tokens=False).ids)
    return c


def select_tokens(q: QwenBPE, freq: Counter, budget: int, kept: set[str] | None = None) -> set[str]:
    """Greedy by frequency, adding each token's missing parent chain while it fits in `budget` non-byte tokens."""
    kept = set(kept or ())
    def size(s): return len(s - q.bytes)
    for t, _ in freq.most_common():
        if t in kept or t in q.bytes:
            continue
        need = q.closure(t)
        if need is None:
            continue
        add = need - kept
        if size(kept) + size(add) <= budget:
            kept |= add
    if size(kept) < budget:  # leftover room: lowest Qwen ids (earliest merges), same closure rule
        for t in sorted(q.producer, key=q.vocab.get):
            if size(kept) >= budget:
                break
            if t in kept:
                continue
            add = q.closure(t) - kept
            if size(kept) + size(add) <= budget:
                kept |= add
    return kept


def build_tokenizer_json(q: QwenBPE, kept: set[str], id_of: dict[str, int], n_ids: int) -> dict:
    """kept: non-special token strings (bytes included); id_of: kept token -> id; specials at ids 0,1."""
    d = json.loads(json.dumps(q.d))
    vocab = {s: i for s, i in id_of.items()}
    keep = set(kept) | set(q.bytes)
    for i, s in enumerate(SPECIALS):
        vocab[s] = i
    d["model"]["vocab"] = vocab
    d["model"]["merges"] = [f"{a} {b}" if isinstance(q.d["model"]["merges"][0], str) else [a, b]
                            for a, b in q.merges if a in keep and b in keep and a + b in keep]
    d["added_tokens"] = [{"id": i, "content": s, "single_word": False, "lstrip": False, "rstrip": False,
                          "normalized": False, "special": True} for i, s in enumerate(SPECIALS)]
    assert len(vocab) == n_ids and sorted(vocab.values()) == list(range(n_ids))
    return d


def build_pruned(q: QwenBPE, freq: Counter, v_total: int) -> dict:
    budget = v_total - len(SPECIALS) - 256
    kept = select_tokens(q, freq, budget)
    rest = sorted(kept - q.bytes, key=q.vocab.get)
    order = sorted(q.bytes, key=q.vocab.get) + rest
    id_of = {s: i + len(SPECIALS) for i, s in enumerate(order)}
    return build_tokenizer_json(q, kept | q.bytes, id_of, v_total)


def patch_ours(q: QwenBPE, ours: dict, freq: Counter) -> tuple[dict, dict]:
    """ID-preserving pruned-Qwen 8K: the pruned-Qwen selection for our vocab size, with every selected token
    that is also in our vocab keeping our id; the other selected tokens take the remaining ids by frequency.

    A strict "keep all 7,803 of our Qwen tokens" patch is impossible at 8,192: their Qwen merge-parent chains
    need `strict_extra_parents_needed` tokens that are not in our vocab, more than the freed slots."""
    ov = ours["model"]["vocab"]
    n = max(ov.values()) + 1
    sp = {a["content"] for a in ours["added_tokens"] if a.get("special")}
    in_q = {s for s in ov if s in q.vocab and s not in sp}
    freed = [i for s, i in ov.items() if s not in in_q and s not in sp]
    strict = set()
    for s in in_q:
        c = q.closure(s)
        strict |= (c - in_q) if c else set()
    kept = select_tokens(q, freq, n - len(sp) - 256) | q.bytes
    keep_ours = {s for s in kept if s in in_q}
    id_of = {s: ov[s] for s in keep_ours}
    used = set(id_of.values()) | {ov[s] for s in sp}
    free_ids = [i for i in range(n) if i not in used]
    new = sorted(kept - set(id_of), key=lambda t: (-freq.get(t, 0), q.vocab[t]))
    assert len(new) == len(free_ids), (len(new), len(free_ids))
    id_of.update(zip(new, free_ids))
    stats = {"ours_vocab": n, "specials": len(sp), "ours_tokens_also_in_qwen": len(in_q),
             "ours_non_qwen_slots": len(freed), "strict_extra_parents_needed": len(strict),
             "ours_tokens_kept_with_same_id": len(keep_ours), "ours_qwen_tokens_dropped": len(in_q) - len(keep_ours),
             "new_tokens_added": len(new)}
    return build_tokenizer_json_ids(q, set(id_of), id_of, ours, n), stats


def build_tokenizer_json_ids(q: QwenBPE, kept: set[str], id_of: dict[str, int], ours: dict, n: int) -> dict:
    d = json.loads(json.dumps(q.d))
    vocab = dict(id_of)
    for a in ours["added_tokens"]:
        vocab[a["content"]] = a["id"]
    keep = set(kept) | set(q.bytes)
    d["model"]["vocab"] = vocab
    d["model"]["merges"] = [f"{a} {b}" for a, b in q.merges if a in keep and b in keep and a + b in keep]
    d["added_tokens"] = ours["added_tokens"]
    assert len(vocab) == n and sorted(vocab.values()) == list(range(n)), (len(vocab), n)
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen", required=True)
    ap.add_argument("--ours", default="experiments/t64_quality/tokenizer.json")
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--vocabs", default="8192,12288,16384")
    a = ap.parse_args()
    qd = json.loads(Path(a.qwen).read_text())
    q = QwenBPE(qd)
    qtok = Tokenizer.from_file(a.qwen)
    texts = [json.loads(l)["text"] for l in Path(a.train_jsonl).read_text().splitlines() if l.strip()]
    freq = count_tokens(qtok, texts)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "train_token_freq.json").write_text(json.dumps(freq.most_common(), ensure_ascii=False))
    for v in map(int, a.vocabs.split(",")):
        d = build_pruned(q, freq, v)
        (out / f"pruned_qwen_{v}.json").write_text(json.dumps(d, ensure_ascii=False))
        print("built", v, len(d["model"]["vocab"]), len(d["model"]["merges"]))
    ours = json.loads(Path(a.ours).read_text())
    d, stats = patch_ours(q, ours, freq)
    (out / "ours_patched_8192.json").write_text(json.dumps(d, ensure_ascii=False))
    (out / "ours_patched_stats.json").write_text(json.dumps(stats, indent=1))
    print("patched", stats)


if __name__ == "__main__":
    main()
