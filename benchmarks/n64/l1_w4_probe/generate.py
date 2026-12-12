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


def matrix_ops(blob, outputs, inputs):
    assert __debug__ and (outputs,inputs) in ((512,512),(128,512),(512,128))
    groups = inputs//64
    n = groups*(outputs//8)
    assert len(blob) == 1+n*258
    e = blob[0]
    assert e in (0,1)
    weight = blob[1:1+n*256]
    scale = [x << e for x in struct.unpack_from(f">{n}H",blob,1+n*256)]
    assert min(scale)>0 and max(scale)<=65534
    # Independent decode from the original planar 16-bit words.
    rows = []
    for i in range(outputs):
        codes = []
        for group in range(groups):
            tile = group * (outputs // 8) + i // 8
            for quad in range(16):
                word, = struct.unpack_from(">H", weight, tile * 256 + quad * 16 + 2 * (i % 8))
                codes.extend(((word >> shift) & 15) - 8 for shift in (0, 4, 8, 12))
        rows.append(codes)

    def oracle(a):
        assert len(a) == inputs
        out = []
        for i, row in enumerate(rows):
            acc = 0
            for group in range(groups):
                begin = group * 64
                d = sum(row[k] * a[k] for k in range(begin, begin + 64))
                acc += (d * scale[group * (outputs // 8) + i // 8]) // 512
                assert -(1 << 31) <= acc < 1 << 31
            out.append(acc)
        return out

    # Each DMA record is four eight-row tiles followed by four unsigned multipliers.
    panel = bytearray()
    for base in range(0, outputs, STRIPE):
        for g in range(groups):
            for t in range(4):
                for c in range(g * 64, (g + 1) * 64, 2):
                    for r in range(base + t * 8, base + t * 8 + 8):
                        panel.append((rows[r][c] + 8) | ((rows[r][c + 1] + 8) << 4))
            off = g * (outputs // 8) + base // 8
            panel.extend(struct.pack(">4H", *scale[off:off + 4]))
    assert len(panel) == outputs//32 * groups * 1032
    return bytes(panel), oracle


def build(blob):
    assert __debug__ and len(blob) in (140289, 173057)
    panel,oracle = matrix_ops(blob[:132097],D,D)
    vectors = [struct.unpack_from(">512h", blob, 132097 + i * 1024) for i in range(CASES)]
    assert all(abs(x) <= 8191 for a in vectors for x in a)

    gold = [oracle(fold(a) if mode else a) for mode in (0, 1) for a in vectors]
    if len(blob) == 173057:
        assert blob[140289:] == b"".join(struct.pack(">512i", *row) for row in gold)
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


def f32_scalar(value):
    return struct.unpack(">f", struct.pack(">f", value))[0]


def chain_activation(gate, up):
    """Scalar binary32 operation boundaries match t64_expf and the actual guest."""
    f = f32_scalar
    x = min(-gate, 87.0)
    if x < -86.:
        return f(gate*up)
    y = f(x * float.fromhex("0x1.715476p+0"))
    n = round(y)
    r = f(f(y-n)*float.fromhex("0x1.62e43p-1"))
    p = float.fromhex("0x1.a01a02p-13")
    for a in ("0x1.6c16c2p-10", "0x1.111112p-7", "0x1.555556p-5",
              "0x1.555556p-3", "0x1p-1", "0x1p0", "0x1p0"):
        p = f(f(p*r) + float.fromhex(a))
    return f(f(gate / f(1 + f(p * (2.0 ** n)))) * up)


def compose(blob, parts, gold):
    """Validate both local paths, replacing only fold16 down and its input.

    The four initial projections use captured u1/u2. The down reference
    must be causal even under folding. Never compare a computed folded
    activation to the original full-precision path's pre-recorded one.
    """
    assert len(blob)==98432
    mixture = struct.unpack_from(">16f", blob)
    assert all(0 < p <= 1 for p in mixture)
    assert all(abs(mixture[j]+mixture[j+1]-1)<2e-7 for j in range(0,16,2))
    extra, factors, predictions = [], [], []
    for i in range(2):
        base = 64 + i*32800
        extra += list(struct.unpack_from(">4096f",blob,base))
        factors += list(struct.unpack_from(">8f",blob,base+32768))
        replacement = []
        for j in range(CASES):
            v = extra[-4096+j*512:][:512]
            scale = f32_scalar(max(max(map(abs,v)),f32_scalar(1.e-8))/8191)
            assert scale/64 == factors[-8+j]
            inv = f32_scalar(1/scale)
            replacement.append([round(f32_scalar(x*inv)) for x in v])
        record = parts[4+i][:132097]+b"".join(struct.pack(">512h",*r) for r in replacement)
        folded = build(record)[2][CASES:]
        assert b"".join(struct.pack(">512i",*v) for v in folded)==blob[base+16384:base+32768]
        for t,row in enumerate(folded):
            gold[CASES+t][(4+i)*512:(5+i)*512] = row

    for j,row in enumerate(gold):
        t=j%CASES
        def projection(m):
            a = (factors[(m-4)*8+t] if j>=8 and m>=4 else
                 struct.unpack_from(">f",parts[m],189441+4*t)[0])
            return [f32_scalar(f32_scalar(z)*a) for z in row[m*512:(m+1)*512]]
        for i in range(2):
            act=[chain_activation(g,u) for g,u in zip(projection(2*i),projection(2*i+1))]
            ref=(extra[(i*8+t)*512:(i*8+t+1)*512] if j>=8 else
                 struct.unpack_from(">512f",parts[4+i],173057+2048*t))
            assert struct.pack(">512f",*act)==struct.pack(">512f",*ref)
        predictions += [f32_scalar(f32_scalar(a*mixture[2*t])+f32_scalar(b*mixture[2*t+1]))
                        for a,b in zip(projection(4),projection(5))]
    assert struct.pack(">8192f",*predictions)==blob[65664:]
    h = ['#define W4_CHAIN 1', '#define CHAIN_SHA "'+sha256(blob).hexdigest()+'"']
    for name,values in (("mixture",mixture),("fold_factor",factors),
                        ("fold_raw",extra),("mix_ref",predictions)):
        h += [f"static const float {name}[{len(values)}] ALIGNED = {{"]
        h.extend(",".join(x.hex()+"f" for x in values[i:i+64])+"," for i in range(0,len(values),64))
        h += ["};"]
    return h


def checked_refine(blob, parts, fs):
    """Recompute z→u1→u2 without any captured intermediate input.

    Two 512→128 matrices and a 128→512 matrix reside in RDRAM.
    Scalar binary32 arithmetic here is independent of the training package.
    """
    from math import sqrt
    assert len(blob)==115459
    z = list(struct.unpack_from(">4096f",blob))
    f = f32_scalar
    panel = bytearray()
    project = []
    for k, (rows,cols) in enumerate(((128,512),(128,512),(512,128))):
        start = 16384+k*33025
        matrix, oracle = matrix_ops(blob[start:start+33025],rows,cols)
        panel.extend(matrix)
        project.append(oracle)

    def run(k, x):
        step = f(max(max(map(abs,x)), f(1.e-8))/8191)
        inv = f(1/step)
        q = [round(f(v*inv)) for v in x]
        assert max(map(abs,q)) <= 8191
        integers = project[k](q)
        gold.extend(integers)
        return [f(f(i)*f(step/64)) for i in integers]

    gold = []
    for i in range(CASES):
        x = z[i*512:(i+1)*512]
        for k in (0,1):
            gate,up = run(0,x),run(1,x)
            value = run(2,[chain_activation(g,u) for g,u in zip(gate,up)])
            y = [f(a+b) for a,b in zip(x,value)]
            total = 0.
            for v in y:
                total = f(total+f(v*v))
            inv = f(1/f(sqrt(f(f(total/512)+f(1.e-5)))))
            x = [f(v*inv) for v in y]
            start = 173057+i*2048
            expect = struct.pack(">512f",*x)
            for m in (k,k+2):
                assert expect == parts[m][start:start+2048]
    assert len(gold)==CASES*2*768 and len(panel)==99072
    (fs / "wide.bin").write_bytes(panel)
    h = ['#define W4_REFINE 1', '#define WIDE_SHA "'+sha256(blob).hexdigest()+'"',
         f'#define WIDE_FNV 0x{fnv(panel):08x}u', 'static const float wide_z[4096] ALIGNED = {']
    h.extend(",".join(v.hex()+"f" for v in z[i:i+64])+"," for i in range(0,len(z),64))
    h += ["};", "static const int32_t wide_gold[12288] ALIGNED = {"]
    h.extend(",".join(map(str,gold[i:i+64]))+"," for i in range(0,len(gold),64))
    return h+["};"]


def checked_patch(blob, parts, gold, chain):
    """Verify the signed-byte correction independently, including the causal folded activation."""
    import zlib
    assert len(blob) == 1040 + 4*16384
    head, codes = blob[:16], blob[16:1040]
    magic, version, site, expert, shift, a, b, crc = struct.unpack(">4sBBBBHHI", head)
    assert (magic,version,site,expert,a,b) == (b"C2Q6",1,2,13,44,87)
    assert 1 <= shift <= 23 and crc == zlib.crc32(head[:12]+codes)
    p = struct.unpack(">1024b",codes)
    mixture = struct.unpack_from(">16f",chain)
    values, predictions = [], []
    for fast in range(2):
        for t in range(CASES):
            k = fast * CASES + t
            if fast:
                raw = struct.unpack_from(">512f",chain,64+2048*t)
                step = f32_scalar(max(max(map(abs,raw)),f32_scalar(1.e-8))/8191)
                inv = f32_scalar(1/step)
                v = fold([round(f32_scalar(x*inv)) for x in raw])
            else:
                v = struct.unpack_from(">512h",parts[4],132097+1024*t)
            def factor(e):
                data, pos = (chain,64+32800*e+32768) if fast else (parts[4+e],189441)
                return struct.unpack_from(">f",data,pos+4*t)[0]
            scale0,scale1 = factor(0),factor(1)
            def project(code,scale,prob):
                return f32_scalar(f32_scalar(f32_scalar(code)*scale)*prob)
            for i in range(512):
                d = (v[a]*p[2*i]+v[b]*p[2*i+1]+(1<<(shift-1))) >> shift
                y = gold[k][4*512+i] + d
                assert -2**31 <= y < 2**31
                values.append(y)
                z = project(y,scale0,mixture[2*t])
                z += project(gold[k][5*512+i],scale1,mixture[2*t+1])
                predictions.append(f32_scalar(z))
        base = 1040+32768*fast
        assert struct.pack(">4096i",*values[-4096:]) == blob[base:base+16384]
        assert struct.pack(">4096f",*predictions[-4096:]) == blob[base+16384:base+32768]
    h = ["#define W4_PATCH 1", f"#define CORR_SHIFT {shift}",
         '#define CORR_SHA "'+sha256(blob[:1040]).hexdigest()+'"',
         '#define CORR_ORACLE_SHA "'+sha256(blob).hexdigest()+'"']
    for typ, name, vals in (("int8_t","correction",p), ("int32_t","patched_q6",values),
                            ("float","patched_mix",[x.hex()+"f" for x in predictions])):
        h.append(f"static const {typ} {name}[{len(vals)}] ALIGNED = {{")
        h.extend(",".join(map(str,vals[i:i+64]))+"," for i in range(0,len(vals),64))
        h.append("};")
    return h


def generate(source=None, root=Path("obj"), guard=False, chain=None, refine=None, patch=None):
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
    (root / "options.inc").write_text(f"#define W4_RSP_GUARD {int(guard)}\n#define W4_RSP_REFINE {int(bool(refine))}\n")
    h = [f'#define W4_STREAM {int(stream)}', f'#define W4_QKV {int(qkv)}', f'#define SOURCE_SHA "{sha256(blob).hexdigest()}"',
         f'#define PANEL_FNV 0x{fnv(panel):08x}u',
         f'#define PARTIAL_FNV 0x{fnv(panel[:74304]):08x}u',
         f'#define SHORT_FNV 0x{fnv(panel[:16512]):08x}u']
    assert not chain or stream and guard
    h += compose(Path(chain).read_bytes(),parts,gold) if chain else ["#define W4_CHAIN 0"]
    assert not patch or (chain and not refine)
    h += checked_patch(Path(patch).read_bytes(),parts,gold,Path(chain).read_bytes()) if patch else ["#define W4_PATCH 0"]
    assert not refine or chain
    h += checked_refine(Path(refine).read_bytes(),parts,fs) if refine else ["#define W4_REFINE 0"]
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
    parser.add_argument("--chain")
    parser.add_argument("--refine")
    parser.add_argument("--patch")
    options = parser.parse_args()
    generate(options.source, guard=options.guard, chain=options.chain, refine=options.refine, patch=options.patch)
