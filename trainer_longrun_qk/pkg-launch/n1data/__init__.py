"""N1 five-plane contract and read-only historical audit."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

CONTEXT = 512
MAX_CARRY = 32
VOCAB = 2048
X, Y, SEGMENT, POSITION, SUPERVISION = range(5)
LONG_DOCUMENTS = "long-eos-reset-v1"


class LongDocumentRows:
    """Reconstruct document-local history on slices of the pinned long cut.

    The source never feeds EOS to the model. Its Y plane preserves EOS at
    each document end. Every non-final piece with no EOS fills an entire
    row. Ignore historical segment and position planes when computing the
    replacement. Neither the source rows nor their order are changed.
    """

    def __init__(self, source):
        if (source.ndim != 3 or source.shape[1:] != (5, CONTEXT)
                or source.dtype != np.dtype("<i2")):
            raise ValueError("expected the five-plane int16 long cut")
        self.source = source

    def __len__(self):
        return len(self.source)

    def __getitem__(self, key):
        if not isinstance(key, slice) or key.step not in (None, 1):
            raise ValueError("read contiguous batches in manifest order")
        batch = np.array(self.source[key], order="C", copy=True)
        if not len(batch):  # the final checkpoint binds the empty next batch
            return batch
        x, y, seg, pos, supervised = batch.transpose(1, 0, 2)
        live = x > 0
        if (np.any(x < 0) or np.any(x >= VOCAB) or np.any(y < 0) or np.any(y >= VOCAB)
                or not live[:, 0].all() or np.any(~live[:, :-1] & live[:, 1:])
                or np.any(y[~live] != 0) or not np.array_equal(supervised, live)):
            raise ValueError("invalid long-cut token, padding or supervision")
        if np.any((y[:, :-1] != 0) & (y[:, :-1] != x[:, 1:])):
            raise ValueError("non-EOS discontinuity in long-cut row")
        starts = np.zeros_like(live)
        starts[:, 0] = True
        starts[:, 1:] = live[:, 1:] & (y[:, :-1] == 0)
        columns = np.arange(CONTEXT, dtype=np.int16)
        seg[:] = np.where(live, np.cumsum(starts, axis=1, dtype=np.int16) - 1, -1)
        pos[:] = np.where(live, columns - np.maximum.accumulate(
            np.where(starts, columns, 0), axis=1), 0)
        return batch


@dataclass(frozen=True)
class SourceRecord:
    """Unpadded piece with contiguous source offsets starting at offset.

    continues_previous joins the immediately preceding record's context. It
    requires identical document identity and adjacent offsets. False starts a
    new segment, including an explicit context break within one document.
    """

    document_id: str
    offset: int
    x: Sequence[int]
    y: Sequence[int]
    valid: Sequence[bool | int]
    continues_previous: bool
