"""Materialize a checked, uncompressed PI source and matched SP/CPU workloads."""
from pathlib import Path
import hashlib
import json
import struct
import argparse
import zlib

PI, SP, CPU = 1, 2, 4
CACHED, REPEAT = 8, 16
HOT_WORDS = 1024
TILE = 1032
PANELS = (56 * TILE, 72 * TILE, 262144)
LARGE = 1370496
DESTINATIONS = (0x201000, 0x301000, 0x401000, 0x601000)
SS, CS = 0x250000, 0x2A0000
ARENA = (0x200000, 0x642000)
GUARD = 64


def asset():
    x = 0x11521344
    dst = bytearray()
    for _ in range(LARGE // 4):
        x = (x * 1664525 + 1013904223) & 0xFFFFFFFF
        dst.extend(struct.pack(">I", x))
    return bytes(dst)


def build(cache=False):
    image = asset()
    result = []

    def add(pi, n, mask, other):
        assert pi in DESTINATIONS and n % 8 == other % 8 == 0
        assert 0 < n <= len(image) and other <= max(PANELS)
        spans = [(pi - GUARD, pi + n + GUARD), (SS, SS + other), (CS, CS + other)]
        if n == LARGE:
            assert pi == 0x401000
        assert all(ARENA[0] <= a < b <= ARENA[1] for a, b in spans)
        for (_, end), (start, _) in zip(sorted(spans), sorted(spans)[1:]):
            assert end <= start
        result.append(dict(pi=pi, n=n, mask=mask, other=other,
                           crc=zlib.crc32(image[:n]), band=pi >> 20, selector=2*(pi >> 21)))

    # Fixed SP and CPU consumers. The 0x601000 destination is the geometry holdout.
    for n in PANELS:
        for m in (SP, CPU, SP | CPU):
            add(DESTINATIONS[0], n, m, n)
        for pi in DESTINATIONS:
            for m in (0, SP, CPU, SP | CPU):
                add(pi, n, m | PI, n)
    # Large PI crosses a band. Controlled short consumers do not wrap.
    for m in (0, SP, CPU, SP | CPU):
        add(0x401000, LARGE, m | PI, 72*TILE)
    if cache:
        # Factorial KSEG0/KSEG1 x streaming/repeating. Each arm consumes exactly
        # the same values. Hot arms read from a 4 KiB ring. Timing excludes the
        # common warm-up. Retain all 61 controls at their old indices.
        controls = tuple(result)
        for variant in (CACHED, REPEAT, CACHED | REPEAT):
            for c in controls:
                if c['mask'] & CPU:
                    add(c['pi'], c['n'], c['mask'] | variant, c['other'])
        assert all(c['other'] % 64 == 0 for c in result)
    return result, image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', action='store_true')
    cache = parser.parse_args().cache
    cases, src = build(cache)
    version = 3 if cache else 2
    obj = Path("obj")
    fs = obj/"fsroot"
    fs.mkdir(exist_ok=True, parents=True)
    (fs/"payload.bin").write_bytes(src)
    sha = hashlib.sha256(src).hexdigest()
    (obj/"cases.json").write_text(json.dumps(dict(version=version, sha=sha, cases=cases), indent=2))
    with (obj/"fixture.h").open("w") as h:
        h.write(f'#define SOURCE_TAG "{sha[:8]}"\n')
        h.write(f'#define PANEL_VERSION "{version}"\n')
        h.write(f'#define CACHE_PANEL {int(cache)}\n')
        h.write(f'#define HOT_WORDS {HOT_WORDS}u\n')
        for k, v in dict(N_CASES=len(cases), SOURCE_BYTES=len(src), TILE_BYTES=TILE,
                         SP_BASE=SS, CPU_BASE=CS, ARENA_START=ARENA[0],
                         ARENA_END=ARENA[1], PAD=GUARD).items():
            h.write(f'#define {k} {v}u\n')
        h.write('static const task cases[N_CASES] = {\n')
        for c in cases:
            h.write('    { %(pi)uu, %(n)uu, %(mask)uu, %(other)uu, 0x%(crc)08xu },\n' % c)
        h.write('};\n')


if __name__ == '__main__':
    main()
