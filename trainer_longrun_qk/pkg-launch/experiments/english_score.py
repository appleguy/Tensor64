"""Shared native English panel construction, first-line scoring and held-text likelihood."""
import math
import subprocess
import time


def decoded_prompts(streams, decoder, selection):
    """Recover the same plain strings from the old prompt-only ID files, in order."""
    reword, everyday, digest = selection
    ids = []
    for name, stride, start in (("reword", 3, reword), ("q98", 5, everyday)):
        for line in streams[name].splitlines()[start::stride]:
            _, size, *tokens = map(int, line.split())
            if len(tokens) != size:
                raise ValueError("Prompt token count differs")
            ids.append(tokens)
    packed = "".join(f"40 {len(row)} {' '.join(map(str, row))}\n" for row in ids).encode()
    if len(ids) != 317 or subprocess.check_output(["zhash", "-"], input=packed).decode().split()[0] != digest:
        raise ValueError("Wrong English prompt selection or order")
    return [decoder.decode(row, skip_special_tokens=False) for row in ids]


def answers(lm, texts):
    replies = lm.first_line(texts, cap=40)
    for i, row in enumerate(replies):
        row.update(id=i, length=len(row["tokens"]) + int(row["stop"] is not None))
    return replies


def likelihood(lm, records, *, timing=None):
    """Sum conditional bits over the exact continuation bytes. Do not score the context or EOS."""
    requests, rows = [], []
    for record in records:
        context, continuation = record["context"], record["continuation"]
        prefix = lm.tok_encode(context)
        joined = lm.tok_encode(context + continuation)
        tail = joined[len(prefix):]
        if not prefix or not tail or joined[:len(prefix)] != prefix or len(joined) - 1 > lm.max_length:
            raise ValueError("A held context is empty, split inside a token or would require truncation")
        if lm.tokenizer.decode(joined, skip_special_tokens=False) != context + continuation:
            raise ValueError("Held text did not round-trip")
        requests.append((None, prefix, tail))
        rows.append(dict(doc=record["doc"], start=record["start"], end=record["end"],
                         bytes=len(continuation.encode("utf-8")), pieces=len(tail)))
    if timing is None:
        scores = lm._loglikelihood_tokens(requests)
    else:
        # Read the identical batches once. Python scalars from the adapter synchronize CUDA.
        scores = []
        for first in range(0, len(requests), lm.batch_size):
            batch = requests[first:first + lm.batch_size]
            start = time.perf_counter()
            scores.extend(lm._loglikelihood_tokens(batch))
            elapsed = time.perf_counter() - start
            if first:  # Keep the first batch in the score, out of the warm timings.
                timing.append(dict(first=first, count=len(batch), seconds=elapsed,
                                   bytes=sum(r["bytes"] for r in rows[first:first + len(batch)])))
    for row, (logp, _) in zip(rows, scores, strict=True):
        row["bits"] = -logp / math.log(2)
    size = sum(row["bytes"] for row in rows)
    return dict(records=rows, bytes=size, bits_per_byte=math.fsum(row["bits"] for row in rows) / size)
