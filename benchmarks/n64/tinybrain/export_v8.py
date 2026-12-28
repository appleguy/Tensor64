"""Emit TinyBrain V8 native GGUF or an explicitly tagged stripe32 image."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

from active_experts import BLOB
import v8_value_stripe32 as stripe
from weight_mix import mixed_models
from weight_pair import Q4


IMAGE_BYTES = 239_386_336
VALUES = [f"blk.{i}.attn_v.weight" for i in range(12)]
STRIPE_MAGIC = b"V8S1"
STREAM_CHUNK = 1 << 20


def value_segments(q4, q8, *, stripe32):
    """Validate the layout before yielding metadata and source-backed views."""
    other = {tensor.name: tensor for tensor in q8.tensors}
    names = {tensor.name for tensor in q4.tensors}
    if (q4.alignment != 32 or len(q4.tensors) != 122 or len(names) != 122
            or len(q8.tensors) != 122 or other.keys() != names):
        raise ValueError("unexpected V8 publisher tensor directory")
    header = bytearray(q4.data[:q4.data_offset])
    if header[:8] != b"GGUF\x03\x00\x00\x00":
        raise ValueError("expected native GGUF v3 publisher metadata")
    if stripe32:
        header[:4] = STRIPE_MAGIC
    sources = memoryview(q4.data), memoryview(q8.data)
    jobs, swaps, cursor = [], [], 0
    for base in q4.tensors:
        value = base.name in VALUES
        tensor = other[base.name] if value else base
        if value:
            if (base.tensor_type.name not in ("Q4_K", "Q6_K")
                    or tensor.tensor_type.name != "Q8_0"
                    or tuple(base.shape) != (768, 256) or tuple(tensor.shape) != (768, 256)
                    or tensor.n_bytes != stripe.BAND_BYTES * stripe.VALUE_BANDS):
                raise ValueError(f"unexpected V source {base.name}")
            swaps.append(base.name)
        field = base.field
        at = field.offset + sum(part.nbytes for part in field.parts[:-2])
        end = tensor.data_offset + tensor.n_bytes
        if (field.parts[-2].nbytes != 4 or field.parts[-1].nbytes != 8
                or struct.unpack_from("<IQ", header, at) != (
                    int(base.tensor_type), base.data_offset - q4.data_offset)
                or tensor.n_bytes % q4.alignment or end > len(sources[value])):
            raise ValueError(f"invalid V8 publisher extent: {base.name}")
        jobs.append((len(header) + cursor, sources[value][tensor.data_offset:end], value))
        struct.pack_into("<IQ", header, at, int(tensor.tensor_type), cursor)
        cursor += tensor.n_bytes
    if swaps != VALUES or len(header) + cursor != IMAGE_BYTES:
        raise ValueError("unexpected V8 tensor replacements or image length")
    yield 0, header
    for at, data, value in jobs:
        if value and stripe32:
            for delta, packed in stripe.iter_packed_bands(data):
                yield at + delta, packed
        else:
            yield at, data


def stripe32_segments(q4, q8):
    """Yield explicitly tagged stripe32 bytes, packing at most one band."""
    return value_segments(q4, q8, stripe32=True)


def write_segment(output, block):
    pending = memoryview(block)
    while pending:
        count = output.write(pending)
        if not count:
            raise OSError("short V8 output write")
        pending = pending[count:]


def stream_values(q4, q8, output, *, stripe32):
    for path, pin in ((q4, Q4), (q8, BLOB)):
        digest = subprocess.check_output(["zhash", str(path.resolve(strict=True))],
                                         text=True).split()
        if not digest or digest[0] != pin:
            raise ValueError("input does not match the pinned publisher release")
    sys.path.insert(0, str(Path.home() / "llama.cpp/gguf-py"))
    from gguf import GGUFReader

    sources = GGUFReader(str(q4), "r"), GGUFReader(str(q8), "r")
    for _, block in value_segments(*sources, stripe32=stripe32):
        view = memoryview(block)
        for start in range(0, len(view), STREAM_CHUNK):
            write_segment(output, view[start:start + STREAM_CHUNK])
    output.flush()


def stream_stripe32(q4, q8, output):
    stream_values(q4, q8, output, stripe32=True)


@contextmanager
def v8_image(q4, q8, *, metadata=None):
    """Keep the canonical mixed image alive until the consumer finishes."""
    if not hasattr(os, "memfd_create"):
        raise RuntimeError("V8 export requires Linux with os.memfd_create")
    paths = {"Q4": q4, "Q8": q8}
    for key, pin in (("Q4", Q4), ("Q8", BLOB)):
        digest = subprocess.check_output(["zhash", paths[key]], text=True).split()
        if not digest or digest[0] != pin:
            raise ValueError(f"{key} input does not match the pinned publisher release")
    images, info, handles = mixed_models(paths, ["V8"])
    try:
        fd, = handles
        layout = info["V8"]
        if (layout["swaps"] != VALUES or layout["bytes"] != IMAGE_BYTES
                or os.fstat(fd).st_size != IMAGE_BYTES):
            raise ValueError("unexpected V8 tensor replacements or image length")
        if metadata is not None:
            metadata.update(layout)
        yield images["V8"], fd
    finally:
        for fd in handles:
            os.close(fd)


def stream(fd, output):
    """Read from offset zero regardless of the descriptor's current position."""
    offset = 0
    while offset < IMAGE_BYTES:
        block = os.pread(fd, min(STREAM_CHUNK, IMAGE_BYTES - offset), offset)
        if not block:
            raise OSError(f"short V8 image at byte {offset}")
        write_segment(output, block)
        offset += len(block)
    output.flush()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("q4", type=Path, help="publisher Q4_K_M GGUF")
    parser.add_argument("q8", type=Path, help="publisher Q8_0 GGUF")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", nargs=argparse.REMAINDER,
                      help="run READER MODEL [ARGS...] with the native image as MODEL")
    mode.add_argument("--stream-native", action="store_true",
                      help="stream native GGUF directly from publisher tensor views")
    mode.add_argument("--stripe32", action="store_true",
                      help="stream V8S1 bytes and print a layout manifest to stderr")
    args = parser.parse_args(argv)
    if args.run == []:
        parser.error("--run needs a reader executable")
    if args.run is None and sys.stdout.isatty():
        parser.error("pipe the binary image to a consumer or use --run")
    try:
        if args.stream_native:
            stream_values(args.q4, args.q8, sys.stdout.buffer, stripe32=False)
            return 0
        if args.stripe32:
            stream_stripe32(args.q4, args.q8, sys.stdout.buffer)
            print(json.dumps(dict(magic=STRIPE_MAGIC.decode(), layout=stripe.LAYOUT,
                                  bytes=IMAGE_BYTES)), file=sys.stderr)
            return 0
        with v8_image(args.q4, args.q8) as (path, fd):
            if args.run:
                return subprocess.run([args.run[0], path, *args.run[1:]],
                                      pass_fds=(fd,)).returncode
            stream(fd, sys.stdout.buffer)
    except (ImportError, OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"V8 export failed: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# Author · sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.23
