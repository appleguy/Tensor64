"""Build a 512 by 512 L1 panel with the exact signed Q6 scalar oracle.

Optional private input = canonical W4 tensor body followed by 8 BE int16
activation vectors and both sets of BE int32 decoder results. No raw training
documents, weights or generated artifacts belong in source control.
"""
from hashlib import sha256
from pathlib import Path
import argparse
import random
import struct

D = 512
STRIPE = 32
CASES = 8


def fnv(b):
    v = 2166136261
    for x in b:
        v = ((v ^ x) * 16777619) & 0xffffffff
    return v


def synth():
    r = random.Random(438133)
    weight = bytes(r.getrandbits(8) for _ in range(131072))
    scales = [1, 511, 512, 513, 32767, 32766, 16384, 1023]
    scales.extend(r.randint(1, 3072) for _ in range(512 - len(scales)))
    vectors = [r.randint(-8191, 8191) for _ in range(CASES * D)]
    vectors[:D] = [-8191, 8191, 8191, -8191, 0, 1, -1, -8] * 64
    return bytes([1]) + weight + struct.pack(">512H4096h", *scales, *vectors)


def fold(a):
    return [x if i % 2 == 0 else round(x / 16) * 16 for i, x in enumerate(a)]


def build(blob):
    assert __debug__ and len(blob) in (140289, 173057)
    e = blob[0]
    assert e in (0, 1)
    weight = blob[1:131073]
    scale = [x << e for x in struct.unpack_from(">512H", blob, 131073)]
    assert min(scale) > 0 and max(scale) <= 65534
    vectors = [struct.unpack_from(">512h", blob, 132097 + i * 1024) for i in range(CASES)]
    assert all(abs(x) <= 8191 for a in vectors for x in a)

    # Independent decode from the original planar 16-bit words.
    rows = []
    for i in range(D):
        codes = []
        for group in range(8):
            tile = group * 64 + i // 8
            for quad in range(16):
                word, = struct.unpack_from(">H", weight, tile * 256 + quad * 16 + 2 * (i % 8))
                codes.extend(((word >> shift) & 15) - 8 for shift in (0, 4, 8, 12))
        rows.append(codes)

    def oracle(a):
        out = []
        for i, row in enumerate(rows):
            acc = 0
            for group in range(8):
                begin = group * 64
                d = sum(row[k] * a[k] for k in range(begin, begin + 64))
                acc += (d * scale[group * 64 + i // 8]) // 512
                assert -(1 << 31) <= acc < 1 << 31
            out.append(acc)
        return out

    gold = [oracle(fold(a) if mode else a) for mode in (0, 1) for a in vectors]
    if len(blob) == 173057:
        assert blob[140289:] == b"".join(struct.pack(">512i", *row) for row in gold)
    # Each DMA record is four eight-row tiles followed by four unsigned multipliers.
    panel = bytearray()
    for base in range(0, D, STRIPE):
        for g in range(8):
            for t in range(4):
                for c in range(g * 64, (g + 1) * 64, 2):
                    for r in range(base + t * 8, base + t * 8 + 8):
                        panel.append((rows[r][c] + 8) | ((rows[r][c + 1] + 8) << 4))
            off = g * 64 + base // 8
            panel.extend(struct.pack(">4H", *scale[off:off + 4]))
    assert len(panel) == 16 * 8 * 1032
    return bytes(panel), vectors, gold


def issue(fast):
    """Keep the hold time from LUV to VAND and from VAND to MAC above four cycles."""
    v = lambda i: f"$v{i:02d}"
    select = lambda n, k: f"{v(n + k // 8)}.e{k % 8}"
    code = []
    def put(op):
        code.append("    " + op)
    for i in range(4):
        put(f"luv {v(12+i)}, 0, {i*8}, t4")
    put("lhu t7, 0(t5)")
    put("mtc2 t7, $v22.e0")
    for i in range(34):
        if i < 32:
            j = i % 4
            put(f"vand {v(16+j)}, {v(12+j)}, $v20.e0")
            op = "vmudh" if i == 0 else "vmadh"
            put(f"{op} $v31, {v(12+j)}, {select(0,2*i)}")
            if i < 28:
                put(f"luv {v(12+j)}, 0, {(i+4)*8}, t4")
        if i >= 2:
            k = i - 2
            hi = v(16 + k % 4)
            put(f"vmadh $v31, {hi}, {select(0,2*k+1)}")
            if not fast:
                put(f"vmadm $v31, {hi}, {select(8,k)}")
    return "\n".join(code) + "\n"


def generate(source=None, root=Path("obj")):
    blob = Path(source).read_bytes() if source else synth()
    panel, activations, gold = build(blob)
    fs = root / "fsroot"
    fs.mkdir(parents=True, exist_ok=True)
    (fs / "panel.bin").write_bytes(panel)
    (root / "exact.inc").write_text(issue(False))
    (root / "fast.inc").write_text(issue(True))
    h = [f'#define SOURCE_SHA "{sha256(blob).hexdigest()}"',
         f'#define PANEL_FNV 0x{fnv(panel):08x}u',
         f'#define PARTIAL_FNV 0x{fnv(panel[:74304]):08x}u',
         f'#define SHORT_FNV 0x{fnv(panel[:16512]):08x}u']
    for decl, data in [("int16_t acts", activations), ("int32_t gold", gold)]:
        h.append(f"static const {decl}[{len(data)}][512] ALIGNED = {{")
        h.extend("{" + ",".join(map(str, row)) + "}," for row in data)
        h.append("};")
    (root / "fixture.h").write_text("\n".join(h) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source")
    generate(parser.parse_args().source)
