"""Emit TinyBrain V8 GGUF bytes on stdout or run a reader on a Linux memfd."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import sys

from active_experts import BLOB
from weight_mix import mixed_models
from weight_pair import Q4


IMAGE_BYTES = 239_386_336
VALUES = [f"blk.{i}.attn_v.weight" for i in range(12)]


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
        block = os.pread(fd, min(1 << 20, IMAGE_BYTES - offset), offset)
        if not block:
            raise OSError(f"short V8 image at byte {offset}")
        pending = memoryview(block)
        while pending:
            count = output.write(pending)
            if not count:
                raise OSError("short V8 output write")
            pending = pending[count:]
        offset += len(block)
    output.flush()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("q4", type=Path, help="publisher Q4_K_M GGUF")
    parser.add_argument("q8", type=Path, help="publisher Q8_0 GGUF")
    parser.add_argument("--run", nargs=argparse.REMAINDER,
                        help="run READER MODEL [ARGS...] with the image as MODEL")
    args = parser.parse_args(argv)
    if args.run == []:
        parser.error("--run needs a reader executable")
    if args.run is None and sys.stdout.isatty():
        parser.error("pipe the binary GGUF to a consumer or use --run")
    try:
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
