"""Independently reconcile the isolated Ares framebuffer-recovery capture."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import zlib

PINS = {
    "log": "638aaa58bf4ad597b7b8b507b51eb61c379df575fd741d1438b26e427d6e6c6a",
    "rom": "aa6a9832fa4373365dbf9b6b82e34281d0e01ea466b574fb19ecbc15de8040cf",
    "ares": "7a49f00f96a691458461d7c9cf453d95c0f5c054389bbd87c253987b8b6fa345",
    "source": "b0d07c4cbb7e83ee3fadd7036a03b7b9c8f5893c555e22a13b57b7e360b8b405",
}
COUNT = 256 * 64
KEYS = (("copy", "ci8"), ("copy", "ci4"), ("1cycle", "ci8"), ("1cycle", "ci4"),
        ("comb_tex_x_prim", "ci8"))


def oracle_inputs():
    state = 0x7464

    def rnd():
        nonlocal state
        state = (state * 1664525 + 1013904223) & 0xffffffff
        return state >> 8

    pal = [rnd() & 65535 for _ in range(256)]
    idx8 = [rnd() & 255 for _ in range(COUNT)]
    idx4 = [c for b in [rnd() & 255 for _ in range(COUNT // 2)] for c in (b >> 4, b & 15)]
    return {"ci8": [pal[c] for c in idx8], "ci4": [pal[c] for c in idx4]}


def comb(color):
    result = 0
    for shift in (1, 6, 11):
        v = (color >> shift) & 31
        expanded = (v << 3) | (v >> 2)
        result |= ((expanded * 128 + 128) >> 11) << shift
    return result


def crc(words):
    return f"{zlib.crc32(struct.pack(f'>{len(words)}H', *words)):08x}"


def read_rows(log, section):
    prefix = f"T64TLUT,{section},"
    for line in log.splitlines():
        if line.startswith(prefix):
            fields = [tuple(kv.split("=", 1)) for kv in line.removeprefix(prefix).split(",")]
            if len(dict(fields)) != len(fields):
                raise ValueError("duplicate diagnostic field")
            yield dict(fields)


def audit(log):
    fill, = read_rows(log, "FILL")
    if (fill["before"], fill["attached"], fill["out0"]) != ("5a5a", "f801", "f801"):
        raise ValueError("framebuffer sentinel/fill did not reconcile")
    end, = read_rows(log, "END")
    raw = list(read_rows(log, "RUN"))
    if tuple((r["mode"], r["fmt"]) for r in raw) != KEYS or end != {"errors": "0", "pass": "1"}:
        raise ValueError("incomplete or re-ordered archived run")
    inputs = oracle_inputs()
    output = []
    for (mode, fmt), r in zip(KEYS, raw, strict=True):
        palette = inputs[fmt]
        combined = mode == "comb_tex_x_prim"
        claimed = [comb(v) for v in palette] if combined else palette
        actual = [v | 1 for v in palette] if mode == "1cycle" else claimed
        mismatch = sum(a != b for a, b in zip(actual, claimed, strict=True))
        first = struct.unpack(">2H", bytes.fromhex(r["out0"]))
        first = tuple(x & 0xfffe for x in first) if combined else first
        if (r["texels"] != str(COUNT) or r["want_crc"] != crc(claimed)
                or r["crc"] != crc(actual) or r["mismatch"] != str(mismatch)
                or first != tuple(actual[:2]) or int(r["xor"], 16) != bool(mismatch)):
            raise ValueError(f"inconsistent output: {mode}/{fmt}")
        output.append(dict(mode=mode, format=fmt, observed_crc32=r["crc"],
                           original_expected_crc32=r["want_crc"], mismatches=mismatch,
                           matches_independent_oracle=True,
                           oracle="RGB combiner x0.5, alpha masked" if combined else
                           "palette with alpha forced to 1" if mode == "1cycle" else "raw palette"))
    return dict(scope="one Ares Metal run, functional only; no hardware timing or throughput",
                sha256=PINS, fill=dict(before=fill["before"], attached=fill["attached"],
                                       after_detach=fill["out0"]),
                arbitrary_16_bit_palette_exact_modes=["copy/ci8", "copy/ci4"],
                hardware_release=False, rows=output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in PINS:
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    for arg, expected in PINS.items():
        if hashlib.sha256(getattr(a, arg).read_bytes()).hexdigest() != expected:
            raise ValueError(f"unexpected {arg} bytes")
    print(json.dumps(audit(a.log.read_text(errors="replace")), indent=2, sort_keys=True))
