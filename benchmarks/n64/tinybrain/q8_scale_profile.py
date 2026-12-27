"""Read the pinned TinyBrainBot v6 GGUF's tied head and count FP16 scale classes."""

import argparse
from collections import Counter
import json
import struct


# Same pinned GGUF layout as tinybrain.c::bind_model. Read only the header,
# the first two directory records and the tied table. No decoder or card I/O.
FILE_SIZE, DIRECTORY, DATA = 408867040, 759477, 767200
WIDTH, VOCAB, ROWS = 768, 32000, 128
BLOCK = struct.Struct("<H32x")
BAND_BYTES = ROWS * (WIDTH // 32) * BLOCK.size


def head_offset(stream):
    if stream.seek(0, 2) != FILE_SIZE:
        raise ValueError("unexpected v6 GGUF byte count")
    stream.seek(0)
    if stream.read(24) != struct.pack("<4sIQQ", b"GGUF", 3, 122, 37):
        raise ValueError("unexpected v6 GGUF header")
    stream.seek(DIRECTORY)
    for name, shape, kind, offset in (
            (b"output_norm.weight", (WIDTH,), 0, 0),
            (b"token_embd.weight", (WIDTH, VOCAB), 8, WIDTH * 4)):
        record = (struct.pack("<Q", len(name)) + name +
                  struct.pack(f"<I{len(shape)}QIQ", len(shape), *shape, kind, offset))
        if stream.read(len(record)) != record:
            raise ValueError("expected v6 tied Q8_0 embedding after output norm")
    return DATA + WIDTH * 4


def classify(histogram):
    """Power-of-two magnitudes include signed values and exact subnormal powers."""
    counts = dict(scales=sum(histogram.values()), distinct_patterns=len(histogram),
                  zero=0, subnormal=0, normal=0, nonfinite=0, negative_sign=0,
                  power_of_two=0)
    for half, frequency in histogram.items():
        mag = half & 0x7fff
        if half & 0x8000:
            counts["negative_sign"] += frequency
        if not mag:
            counts["zero"] += frequency
        elif mag < 0x400:
            counts["subnormal"] += frequency
            if not mag & (mag - 1):
                counts["power_of_two"] += frequency
        elif mag < 0x7c00:
            counts["normal"] += frequency
            if not mag & 0x3ff:
                counts["power_of_two"] += frequency
        else:
            counts["nonfinite"] += frequency
    return counts


def profile(stream):
    stream.seek(head_offset(stream))
    head = Counter()
    bands = []
    for _ in range(VOCAB // ROWS):
        band = stream.read(BAND_BYTES)
        if len(band) != BAND_BYTES:
            raise ValueError("truncated Q8_0 band")
        histogram = Counter(half for half, in BLOCK.iter_unpack(band))
        head.update(histogram)
        bands.append(classify(histogram))
    return dict(classify(head), bands=len(bands),
                min_power_of_two_per_band=min(b["power_of_two"] for b in bands),
                max_power_of_two_per_band=max(b["power_of_two"] for b in bands),
                all_positive_normal_bands=sum(b["normal"] == b["scales"] and
                                              not b["negative_sign"] for b in bands))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", type=argparse.FileType("rb"))
    args = parser.parse_args()
    with args.gguf:
        print(json.dumps(profile(args.gguf), indent=2))
