"""Pipe two small publisher windows to the TBSB guest control-flow test."""
from pathlib import Path
import os
import subprocess
import sys


def run(source, q4, q8):
    from export_v8 import stripe32_segments
    sys.path.insert(0, str(Path.home() / "llama.cpp/gguf-py"))
    from gguf import GGUFReader
    readers = GGUFReader(q4, "r"), GGUFReader(q8, "r")
    blocks = list(stripe32_segments(*readers, stripe32=False))

    def window(sector, count):
        start, end = sector * 512, (sector + count) * 512
        data = b"".join(memoryview(d)[max(0, start-a):min(end-a, len(d))]
                        for a,d in blocks if a < end and a+len(d) > start)
        assert len(data) == count*512
        return data

    exe = Path.cwd()/"tbsb-host"
    if exe.exists():
        raise FileExistsError(exe)
    try:
        subprocess.run(["cc", "-std=c11", "-Wall", "-Werror", "-O2", "-x", "c",
                        "-", "-o", str(exe)], input=source.encode(),
                       env=dict(os.environ, TMPDIR=str(Path.cwd())), check=True)
        subprocess.run([str(exe)], input=window(195829,205)+window(68293,146), check=True)
    finally:
        exe.unlink(missing_ok=True)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    program = (root/"host.c").read_text().replace(
        '#include "guest.inc"', (root/"guest.inc").read_text().split('int main(void)')[0])
    run(program, *sys.argv[1:])
