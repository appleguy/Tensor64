"""Deterministic whole-document, byte-budgeted paired optimizer updates."""
from __future__ import annotations

import numpy as np
from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.stream_documents import paired_windows


def updates(texts, p16, c16, *, byte_budget, batch_size, grad_accum, seq_len=256, excluded=frozenset()):
    """Yield equally padded arm tensors for the same documents at each update.

    Texts are never cut to fit a byte or geometry limit. A document that cannot
    fit even in an empty update raises. Selected held-out SHA256 hashes are
    skipped in both arms. Exhaustion yields a final partial-byte update.
    """
    if min(byte_budget, batch_size, grad_accum, seq_len) < 1:
        raise ValueError("positive scheduling parameters required")
    capacity = batch_size * grad_accum
    pending = None
    source = iter(texts)
    exhausted = False
    while not exhausted or pending is not None:
        docs = []
        nbytes = nrows = 0
        while True:
            if pending is None:
                try:
                    pending = paired_windows(next(source), p16, c16, seq_len=seq_len)
                except StopIteration:
                    exhausted = True
                    break
                if pending["sha256"] in excluded:
                    pending = None
                    continue
            if pending["bytes"] > byte_budget or pending["windows"] > capacity:
                raise ValueError("document exceeds byte budget or update window capacity")
            if nbytes + pending["bytes"] > byte_budget or nrows + pending["windows"] > capacity:
                break
            docs.append(pending)
            nbytes += pending["bytes"]
            nrows += pending["windows"]
            pending = None
        if not docs:
            if exhausted:
                return
            raise ValueError("cannot fit any document in update")
        arms = {}
        for arm in ("p16", "c16"):
            arms[arm] = {name: np.concatenate([doc["arms"][arm][name] for doc in docs], axis=0)
                         for name in ("x", "y", "left", "lengths")}
        # Put at least one labelled row from both arms in every microbatch.
        # Paired row permutation is identical for both arms.
        common = np.flatnonzero((arms["p16"]["lengths"] > 0) & (arms["c16"]["lengths"] > 0))
        if len(common) < grad_accum:
            raise ValueError("too few jointly active rows for the requested accumulation")
        reserved = common[:grad_accum].tolist()
        reserve_set = set(reserved)
        remaining = iter(i for i in range(nrows) if i not in reserve_set)
        order = [-1] * capacity
        for micro, row in enumerate(reserved):
            order[micro * batch_size] = row
        for slot in range(capacity):
            if order[slot] == -1:
                order[slot] = next(remaining, -1)
        for arm in ("p16", "c16"):
            old = arms[arm]
            out = {}
            for name, width, fill in (("x", seq_len, 3), ("y", seq_len, 65535), ("left", 2, 3)):
                target = np.full((capacity, width), fill, dtype="<u2")
                for slot, src in enumerate(order):
                    if src >= 0:
                        target[slot] = old[name][src]
                out[name] = target.reshape(grad_accum, batch_size, width)
            out["real_tokens"] = sum(doc["arms"][arm]["content_tokens"] for doc in docs)
            out["padded_positions"] = capacity * seq_len
            arms[arm] = out
        yield {"bytes": nbytes, "documents": len(docs),
               "document_sha256": [doc["sha256"] for doc in docs], "arms": arms}
