"""Offline prefix table for R1-LUV-v2/v3 expert panels. No trainer dependency.

The hardware guard covers sampled bytes, including weight scales. It does
not replace the export SHA, activation or output verification. Only install
a trusted table after checking both its own digest and the cart identity.
"""
from dataclasses import dataclass
import hashlib
import numpy as np


MATRICES = ("gate", "up", "down")
STRIPE = 8 * 1032
PLANES = 29
LETTERS = 5
RECORDS = LETTERS * PLANES
MATRIX = 16 * STRIPE


@dataclass(frozen=True)
class GuardPlan:
    """One byte per vector lane at every selected complete stripe boundary."""
    tiles: int = 96
    split: bool = False
    final_only: bool = False

    def __post_init__(self):
        if type(self.tiles) is not int or self.tiles % 8 or not 8 <= self.tiles <= 96:
            raise ValueError("requires complete stripes in the physical bank")
        if type(self.split) is not bool or type(self.final_only) is not bool:
            raise ValueError("invalid guard switches")
        if self.split and (self.tiles != 96 or self.final_only):
            raise ValueError("the down tail is specific to the split 96-tile profile")

    def stops(self, kind):
        """Exclusive end stripes. Split down also covers a normal 96+32 read."""
        if kind not in MATRICES:
            raise ValueError("unknown projection")
        if self.final_only:
            return (16,)
        if kind == "down" and self.split:
            return (12, 15, 16)
        return (*range(self.tiles // 8, 16, self.tiles // 8), 16)

    @property
    def stride(self):
        return 8 * sum(len(self.stops(k)) for k in MATRICES)

    @property
    def length(self):
        return self.stride * RECORDS

    def offset(self, letter, expert, kind, stop):
        if (type(letter) is not int or not 0 <= letter < LETTERS or
                type(expert) is not int or not 0 <= expert < PLANES or type(stop) is not int):
            raise ValueError("invalid expert or boundary index")
        j = self.stops(kind).index(stop)
        i = sum(len(self.stops(k)) for k in MATRICES[:MATRICES.index(kind)])
        return self.stride * (letter * PLANES + expert) + 8 * (i + j)


def prefixes(planes):
    """Vectorize across independent matrices. Preserve all within-matrix order."""
    if planes.dtype != np.uint8 or planes.ndim != 2 or planes.shape[1] != MATRIX or not len(planes):
        raise ValueError("expected byte rows of complete expert matrices")
    n = len(planes)
    # Eight scale bytes first. Then alternate unsigned 8-bit add and XOR.
    records = planes.reshape(n, 16, 8, 129, 8).transpose(1, 2, 3, 0, 4).copy()
    result = np.empty((n, 16, 8), np.uint8)
    state = np.zeros((n, 8), np.uint8)
    for j, stripe in enumerate(records):
        for tile in stripe:
            state ^= tile[128]
            for k in range(0, 128, 2):
                state += tile[k]
                state ^= tile[k + 1]
        result[:, j] = state
    return result


def all_prefixes(image):
    """Only accept the validated native Image, never reconstruct from floats."""
    if (image.version, image.index["schema"]) not in ((2, "r1-luv-v2"), (3, "r1-luv-v3")):
        raise ValueError("requires R1 LUV v2 or v3 physical order")
    if image.index["expert_bytes"] != MATRIX * RECORDS * 3:
        raise ValueError("wrong expert geometry")
    # The 29 planes of each projection are contiguous, independent of panel cuts.
    ranges = []
    rows = []
    for l in range(LETTERS):
        for k in MATRICES:
            entry = image.tensors[f"core.{l}.{k}"]
            if (entry["planes"] != PLANES or tuple(entry["shape"]) != (512,512)
                    or entry["kind"] != "w4"):
                raise ValueError("incompatible core matrix")
            start = pos = entry["parts"][0][3]
            for p, begin, count, address, size in entry["parts"]:
                if (address != pos or address % 8 or address != start + p*MATRIX + begin//32*STRIPE
                        or count % 32 or size != count//32*STRIPE):
                    raise ValueError("unexpected panel order")
                pos += size
            if pos-start != PLANES*MATRIX or pos > image.raw.size:
                raise ValueError("bad plane extent")
            ranges.append((start,pos))
            rows.append(image.raw[start:pos].reshape(PLANES,MATRIX))
    spans = sorted(ranges)
    if any(a[1] > b[0] for a,b in zip(spans,spans[1:])):
        raise ValueError("overlapping expert ranges")
    # [letter, projection, expert, stop-1, vector lane]
    return prefixes(np.concatenate(rows)).reshape(LETTERS, 3, PLANES, 16, 8)


def table(digests, plan):
    """Flat 64-bit, PI-aligned entries. No directory in the resident table."""
    if digests.shape != (LETTERS, 3, PLANES, 16, 8) or digests.dtype != np.uint8:
        raise ValueError("bad prefix cube")
    values = [digests[:, i, :, stop-1, :] for i,k in enumerate(MATRICES) for stop in plan.stops(k)]
    payload = np.stack(values, axis=2).tobytes()
    if len(payload) != plan.length:
        raise ValueError("table size does not match profile")
    return payload


def describe(image, digests, plan):
    data = table(digests, plan)
    start = image.index["cartridge_payload"]
    left = (1 << 26) - image.index["program_reserve"] - start - len(data)
    if start % 16 or left < 0:
        raise ValueError("no aligned cart space left")
    return data, dict(schema="r1-luv-guard-v1", cart_sha256=image.index["cart_sha256"],
                      sha256=hashlib.sha256(data).hexdigest(), bytes=len(data),
                      offset=start, remaining=left, stride=plan.stride,
                      stops={k:plan.stops(k) for k in MATRICES})
