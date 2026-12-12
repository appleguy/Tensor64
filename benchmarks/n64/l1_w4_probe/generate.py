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


def digest_prefixes(panel):
    """Per-lane byte permutation, reset at each complete matrix.

    Every single-byte substitution stays distinguishable through later
    permutations. Multiple errors can cancel. This is no substitute for SHA.
    """
    if len(panel) % 8256:
        raise ValueError("partial stripe")
    result = []
    for base in range(0, len(panel), 8256):
        if base % 132096 == 0:
            lanes = [0]*8
        for offset in range(base, base+8256, 1032):
            for j in range(8):
                lanes[j] ^= panel[offset+1024+j]
            for i in range(0, 1024, 8):
                for j in range(8):
                    b = panel[offset+i+j]
                    lanes[j] = (lanes[j] ^ b) if i & 8 else (lanes[j]+b) & 255
        result.append(bytes(lanes))
    return result


def issue(fast, guard=False):
    """One tile modulo-scheduled across a four-tile DMA record.

    512 MACs.  32 LUV, every one hidden by vector math in the steady state.
    Split correction, hoisted high masks and the deferred partial store close
    the loop.  Nothing speculative crosses either end of the current record.
    """
    def v(i):
        return f"$v{i:02d}"

    def select(n, k):
        return f"{v(n + k // 8)}.e{k % 8}"

    vector, scalar = [], {}
    for i in range(34):
        if i < 32:
            j = i % 4
            # The previous epilogue has already formed H0 and H1.
            if i >= 2:
                vector.append(f"vand {v(16+j)}, {v(12+j)}, $v20.e0")
            if guard:
                # LUV has expanded each byte by << 7. Alternate add and
                # xor modulo 256 using $v30. Do not read VCO in this span.
                op = "vxor" if i & 1 else "vaddc"
                vector.append(f"{op} $v30, $v30, {v(12+j)}")
                if i < 2:
                    vector.extend(("vnop", "vnop"))
            vector.append(f"vmadh $v25, {v(12+j)}, {select(0,2*i)}")
            # Last four loads wrap to tile zero at the record boundary.
            scalar[len(vector)] = f"luv {v(12+j)}, 0, {((i+4)%32)*8}, t4"
        if i >= 2:
            k = i - 2
            hi = v(16 + k % 4)
            vector.append(f"vmadh $v25, {hi}, {select(0,2*k+1)}")
            if not fast:
                vector.append(f"vmadm $v25, {hi}, {select(8,k)}")
    assert len(vector) == (94 if fast else 126) + 36*guard

    # One scalar slot after a vector. Restrict stores to avoid load/store
    # hazards exactly two cycles apart, even for the discarded first stripe.
    def place(start, op, store=False):
        while start in scalar or (store and scalar.get(start-2, "").startswith("l")):
            start += 1
        assert start < len(vector)
        scalar[start] = op
        return start

    place(0, "lsv $v22, 0, 0, t5")
    place(6, "lqv $v23, 0, 0, t8")
    place(7, "lqv $v24, 0, 16, t8")
    place(12, "sqv $v27, 0, 0, a0", True)
    last = place(14, "sqv $v28, 0, 16, a0", True)
    place(last+1, "move a0, t8")
    place(26, "addiu t8, t8, 32")
    place(30, "addiu t5, t5, 2")
    place(34, "addiu t6, t6, -1")
    place(38, "addiu t9, t9, 256")
    place(42, "andi t9, t9, 1023")
    # After LUV 31 and before scheduling LUV 0.
    place(max(k for k, x in scalar.items() if x.startswith("luv ") and ", 248," in x)+1,
          "addu t4, t2, t9")
    assert len(scalar) == 44
    code = []
    for i, insn in enumerate(vector):
        code.append(insn)
        if i in scalar:
            code.append(scalar[i])

    # Consecutive VSARs read the forwarded accumulator. VAND, VADDC
    # and VADD can overwrite its low 16 bits once extracted or seeded.
    code.extend([
        "vsar $v25, COP2_ACC_MD",
        "vsar $v26, COP2_ACC_HI",
        "vand $v16, $v12, $v20.e0",
        "vand $v17, $v13, $v20.e0",
        "vmudl $v25, $v25, $v22.e0",
        "vmadm $v26, $v26, $v22.e0",
        "vsar $v27, COP2_ACC_LO",
        "vsar $v28, COP2_ACC_MD",
        "vmudh $v25, $v29, $v21.e0",
        "vmadh $v25, $v31, $v21.e1",
        "vaddc $v27, $v27, $v23",
        "bnez t6, " + (".Lfold" if fast else ".Lexact"),
        "vadd $v28, $v28, $v24",
    ])
    return "\n".join("    " + op for op in code) + "\n"


def generate(source=None, root=Path("obj"), guard=False):
    blob = Path(source).read_bytes() if source else synth()
    panel, activations, gold = build(blob[:173057])
    qkv = len(blob) == 2*189473
    stream = len(blob) == 6*189473
    assert len(blob) in (140289, 173057, 189473) or qkv or stream
    parts = [blob[:189473]]
    if stream:
        # Each matrix owns its inputs and gold. In particular down does
        # not reuse the input to gate/up. Timings exclude the activation.
        for offset in range(189473, len(blob), 189473):
            part = blob[offset:offset+189473]
            matrix, other, labels = build(part[:173057])
            parts.append(part)
            activations += other
            panel += matrix
            gold = [a+b for a,b in zip(gold, labels, strict=True)]
    if qkv:
        # Q followed by K and V in stripe order. Pin each input representation
        # independently. Do not share storage if even one input byte differs.
        part = blob[189473:]
        assert part[132097:140289] == blob[132097:140289]
        assert part[173057:] == blob[173057:189473]
        kv, other, labels = build(part[:173057])
        assert activations == other
        panel += kv
        gold = [a+b for a,b in zip(gold,labels,strict=True)]
    assert not guard or stream
    fs = root / "fsroot"
    fs.mkdir(parents=True, exist_ok=True)
    (fs / "panel.bin").write_bytes(panel)
    (root / "exact.inc").write_text(issue(False,guard))
    (root / "fast.inc").write_text(issue(True,guard))
    (root / "options.inc").write_text(f"#define W4_RSP_GUARD {int(guard)}\n")
    h = [f'#define W4_STREAM {int(stream)}', f'#define W4_QKV {int(qkv)}', f'#define SOURCE_SHA "{sha256(blob).hexdigest()}"',
         f'#define PANEL_FNV 0x{fnv(panel):08x}u',
         f'#define PARTIAL_FNV 0x{fnv(panel[:74304]):08x}u',
         f'#define SHORT_FNV 0x{fnv(panel[:16512]):08x}u']
    for decl, data in [("int16_t acts", activations), ("int32_t gold", gold)]:
        h.append(f"static const {decl}[{len(data)}][{len(data[0])}] ALIGNED = {{")
        h.extend("{" + ",".join(map(str, row)) + "}," for row in data)
        h.append("};")
    if stream or qkv or len(blob) == 189473:
        raw = [f for part in parts for f in struct.unpack_from(">4096f", part, 173057)]
        factors = [f for part in parts for f in struct.unpack_from(">8f", part, 189441)]

        def f32(x):
            return struct.unpack(">f", struct.pack(">f", x))[0]

        h += ['#define W4_FP 1', f'static const float raw[{len(factors)}][512] ALIGNED = {{']
        for i in range(len(factors)):
            vec = raw[i * 512:(i + 1) * 512]
            scale = f32(max(max(map(abs, vec)), f32(1.e-8)) / 8191)
            inv = f32(1 / scale)
            assert scale / 64 == factors[i]
            assert tuple(round(f32(x * inv)) for x in vec) == tuple(activations[i])
            h.append("{" + ",".join(x.hex()+"f" for x in vec) + "},")
        h += ["};", f"static const float factor[{len(factors)}] = {{" + ",".join(x.hex()+"f" for x in factors) + "};"]
    else:
        h += ['#define W4_FP 0']
    if guard:
        h += ["static const uint8_t signature[96][8] ALIGNED = {"]
        h += ["{" + ",".join(map(str,row)) + "}," for row in digest_prefixes(panel)]
        h += ["};"]
    (root / "fixture.h").write_text("\n".join(h) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source")
    parser.add_argument("--guard", action="store_true")
    options = parser.parse_args()
    generate(options.source, guard=options.guard)
