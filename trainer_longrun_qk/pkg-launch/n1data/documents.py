"""Stream complete N1 documents from an EOS-delimited token array."""

from collections.abc import Iterator
from dataclasses import dataclass
import hashlib
from numbers import Integral

import numpy as np

from . import SourceRecord, VOCAB as VOCAB_SIZE

_BLOCK_TOKENS = 1 << 20


@dataclass(frozen=True)
class Document:
    """Absolute first-token index, final EOS index, and content digest."""

    start: int
    stop: int
    digest: str


def _check_tokens(tokens):
    if not isinstance(tokens, np.ndarray) or tokens.ndim != 1 or tokens.dtype.kind != "u" or tokens.itemsize != 2:
        raise ValueError("tokens must be a one-dimensional uint16 array")


def _index(value):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError("document indices and block size must be integers")
    return int(value)


def _digest(tokens, start, end):
    digest = hashlib.sha256()
    for pos in range(start, end, _BLOCK_TOKENS):
        block = np.ascontiguousarray(tokens[pos:min(end, pos + _BLOCK_TOKENS)], dtype="<u2")
        digest.update(memoryview(block).cast("B"))
    return digest.hexdigest()


def iter_documents(tokens: np.ndarray, lo: int, hi: int, *,
                   block_size: int = _BLOCK_TOKENS) -> Iterator[Document]:
    """Yield documents whose opening and closing EOS both fall in [lo, hi).

    The opening EOS is excluded from the digest and the closing EOS is
    included. The scan checks vocabulary bounds before using each block.
    Scan and digest temporary buffers are bounded independently of source size.
    """
    _check_tokens(tokens)
    lo, hi, block_size = _index(lo), _index(hi), _index(block_size)
    if not 0 <= lo <= hi <= len(tokens) or block_size <= 0:
        raise ValueError("invalid document scan interval or block size")

    previous = None
    for first in range(lo, hi, block_size):
        block = tokens[first:min(hi, first + block_size)]
        if np.any(block >= VOCAB_SIZE):
            raise ValueError("token outside N1 vocabulary")
        for relative in np.flatnonzero(block == 0):
            eos = first + int(relative)
            if previous is not None and eos - previous > 2:
                start = previous + 1
                yield Document(start, eos, _digest(tokens, start, eos + 1))
            previous = eos


def as_record(tokens: np.ndarray, doc: Document, source: str) -> SourceRecord:
    """Verify a descriptor and expose zero-copy input and target views.

    Source identifies the original token array. Keep the array immutable
    while scanning it and consuming records.
    """
    _check_tokens(tokens)
    if not isinstance(doc, Document) or not isinstance(source, str) or not source:
        raise ValueError("a Document and a nonempty source identifier are required")
    start, stop = _index(doc.start), _index(doc.stop)
    if not 1 <= start <= stop - 2 or stop >= len(tokens) or tokens[start - 1] != 0 or tokens[stop] != 0:
        raise ValueError("document bounds must include two or more tokens between EOSs")
    x = tokens[start:stop].view()
    y = tokens[start + 1:stop + 1].view()
    for first in range(0, len(x), _BLOCK_TOKENS):
        block = x[first:first + _BLOCK_TOKENS]
        if np.any(block == 0) or np.any(block >= VOCAB_SIZE):
            raise ValueError("document contains an interior EOS or token outside N1 vocabulary")
    if doc.digest != _digest(tokens, start, stop + 1):
        raise ValueError("document digest does not match source tokens")
    x.flags.writeable = y.flags.writeable = False
    valid = np.broadcast_to(True, x.shape)
    return SourceRecord(f"{source}:{start}", 0, x, y, valid, continues_previous=False)
