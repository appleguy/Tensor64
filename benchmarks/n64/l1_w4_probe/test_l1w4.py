"""HOST checks. The two emulator and physical programs compare every lane."""
from array import array
import random
import struct

from benchmarks.n64.l1_w4_probe import generate as g


def test_vmadh_and_unsigned_residue_product():
    # Enumerate every pair byte with signs and endpoints for both activation codes.
    special = [-8191, -8183, -4096, -17, -16, -9, -8, -1, 0, 1, 7, 8, 15, 16, 17, 8184, 8191]
    for a in special:
        for b in special:
            for fast in [True, False]:
                r = g.fold([a,b])[1] if fast else b
                q = r // 16
                for byte in range(256):
                    v = byte << 7
                    h = v & 0x7800
                    extra = h * ((r & 15) << 12)
                    assert extra & 65535 == 0
                    acc = v*a + h*(q-a) + (extra >> 16)
                    d = ((byte & 15)-8)*a + ((byte >> 4)-8)*r
                    assert acc - 1024*(a+r) == d*128


def test_split_scale_and_floor():
    r = random.Random(982)
    samples = [-4194304, -4194303, -65537, -512, -511, -1, 0, 1, 511, 512, 65535, 4194304]
    samples += [r.randint(-4194304, 4194304) for _ in range(3000)]
    for s in [1,2,511,512,1023,32767,32768,65000,65534]:
        for d in samples:
            v = d*128
            assert ((v & 65535)*s >> 16) + (v >> 16)*s == d*s//512


def test_dma_layout_and_floor_after_each_group():
    panel, acts, gold = g.build(g.synth())
    assert len(panel) == 132096
    groups = [panel[i:i+1032] for i in range(0,len(panel),1032)]
    for i in range(16):
        x = g.fold(acts[i%8]) if i >= 8 else acts[i]
        a = array('q',[0])*512
        for j, slab in enumerate(groups):
            first, col = (j//8)*32, (j%8)*64
            scales = struct.unpack_from(">4H", slab, 1024)
            for row in range(32):
                d = 0
                for pair in range(32):
                    b = slab[256*(row//8) + 8*pair + row%8]
                    d += ((b & 15) - 8)*x[col+pair*2] + ((b >> 4) - 8)*x[col+pair*2+1]
                a[first+row] += d * scales[row//8] // 512
        assert list(a) == gold[i]
    assert g.issue(True).count("vmadm ") == 1
    assert g.issue(False).count("vmadm ") == 33
    for fast in (False,True):
        assert g.issue(fast).count("vmadh ") == 65
        assert g.issue(fast).count("luv ") == 32


def test_split_seed_bounds_and_negative_rounding():
    # The even half cannot reach 8192. Check the whole achievable sum.
    bound = 32 * (8191 + 8192)
    for total in range(-bound, bound + 1):
        high, low = divmod(-total, 16)
        assert -32768 <= high <= 32767
        assert high * 16384 + low * 1024 == -1024 * total


def test_pipeline_steady_state_and_dma_boundaries():
    from codesign.event_sim.rsp_pipe import parse_listing, simulate

    for fast, budget in [(False, 555), (True, 427)]:
        program = parse_listing(g.issue(fast))
        # Model only the issued tile instructions. No outer stripe, DMA or CPU.
        timing = simulate(program, repeat=4)
        assert timing.stalls == {"taken_branch": 3}
        assert timing.cycles == budget
        assert timing.as_dict()["dual_issue"] == 4 * 45
        offset = 0
        base = 0
        addresses = [0, 8, 16, 24]
        for _ in range(4):
            for insn in program:
                if insn.op == "luv":
                    addresses.append(base + int(insn.operands[2]))
                if insn.op == "addiu" and insn.operands[0] == "t9":
                    offset += int(insn.operands[2])
                if insn.op == "andi":
                    offset &= int(insn.operands[2])
                if insn.op == "addu" and insn.operands[0] == "t4":
                    base = offset
        assert addresses == list(range(0, 1024, 8)) + [0, 8, 16, 24]


def test_v2_fp32_roundtrip_and_factor_rejection(tmp_path):
    import pytest

    source = bytearray(g.synth())
    for i in range(8):
        struct.pack_into(">h", source, 132097 + 1024*i, 8191)
    panel, vectors, gold = g.build(source)
    data = source + b''.join(struct.pack(">512i", *v) for v in gold)
    data += b''.join(struct.pack(">512f", *v) for v in vectors)
    data += struct.pack(">8f", *([1/64]*8))
    fixture = tmp_path/"fixture.bin"
    fixture.write_bytes(data)
    g.generate(fixture, tmp_path)
    assert "#define W4_FP 1" in (tmp_path/"fixture.h").read_text()
    assert (tmp_path/"fsroot"/"panel.bin").read_bytes() == panel
    fixture.write_bytes(data + data)
    g.generate(fixture, tmp_path)
    header = (tmp_path/"fixture.h").read_text()
    assert "#define W4_QKV 1" in header
    assert "gold[16][1024]" in header
    assert (tmp_path/"fsroot"/"panel.bin").read_bytes() == panel*2
    fixture.write_bytes(data * 6)
    g.generate(fixture, tmp_path)
    header = (tmp_path/"fixture.h").read_text()
    assert "#define W4_STREAM 1" in header
    assert "gold[16][3072]" in header and "raw[48][512]" in header
    assert (tmp_path/"fsroot"/"panel.bin").read_bytes() == panel*6
    broken = data*6
    broken[-1] ^= 1
    fixture.write_bytes(broken)
    with pytest.raises(AssertionError):
        g.generate(fixture, tmp_path)
    data[-1] ^= 1
    bad = data + data
    bad[-1] ^= 1
    fixture.write_bytes(bad)
    with pytest.raises(AssertionError):
        g.generate(fixture, tmp_path)
    fixture.write_bytes(data)
    with pytest.raises(AssertionError):
        g.generate(fixture, tmp_path)


def test_wfour_protocol_identity_and_early_dma(tmp_path):
    import pytest
    from benchmarks.n64.l1_w4_probe import score_l1w4 as score

    rom, log = tmp_path/"fixture.z64", tmp_path/"guest.log"
    for v in ["1", "2", "3", "4"]:
        head = "WFOUR,START," + v + ",E3fix-ceea59df," + "b"*64
        rom.write_bytes(head.encode())
        lines = ["ROM_SHA256=" + score.sha(rom), "ARES_SHA256=" + "1"*64,
                 head + (",11223344,264192,3,8,1" if v == "4" else ",11223344,132096,3,8,1")]
        for t in range(3):
            for k in range(6):
                m = (k + 2*t) % 6
                early = v != "1" and m in (4, 5)
                late = v == "1" and m == 5
                for j in range(8):
                    for z in range(2):
                        fast, case = (j+t+z)&1, (j+t)%8
                        length = 74304 if m == 3 or early and m == 5 else 16512 if m >= 2 else 0
                        start = 2 if early else 80 if late else 12 if length else 0
                        row = [t, m, fast, case, 10, 3, 5, 60, 4 if m else 0, 86, 6, 92, length, start]
                        tail = "03,000f0305,03" if length else "0,0,0"
                        lines.append("WFOUR,R," + ",".join(map(str, row)) + f",{tail},{16*fast+case:08x}")
        count = 8 if v == "4" else 16
        lines.append(f"WFOUR,DONE,{v},1,288,{count},1")

        def check(records):
            log.write_text("\n".join(records) + "\n")
            return score.check(log, rom)

        receipt = check(lines)
        assert receipt["checked_i32"] == (294912 if v == "4" else 147456) and receipt["evidence"] == "EMU"
        prefix = "fused-" if v == "4" else "wide-" if v == "3" else ""
        assert (prefix + "exact-early_long" in receipt["modes"]) == (v != "1")
        assert len(receipt["modes"]) == (36 if v in ("3","4") else 12)
        mixed = lines.copy()
        mixed[-1] = f"WFOUR,DONE,{int(v)%4+1},1,288,16,1"
        with pytest.raises(AssertionError):
            check(mixed)
        swapped = lines.copy()
        swapped[3], swapped[4] = swapped[4], swapped[3]
        with pytest.raises(AssertionError):
            check(swapped)
        if v != "1":
            wrong = lines.copy()
            target = 3 + 4*8*2
            fields = wrong[target].split(",")
            fields[2+score.FIELDS.index("pi_start")] = "12"
            wrong[target] = ",".join(fields)
            with pytest.raises(AssertionError):
                check(wrong)


def test_expert_stream_rejects_shape_pi_and_signature_drift(tmp_path):
    import pytest
    from benchmarks.n64.l1_w4_probe import score_l1w4 as score
    rom, log = tmp_path/"fixture.z64", tmp_path/"guest.log"
    head = "WFOUR,START,5,E3fix-ceea59df," + "b"*64
    rom.write_bytes(head.encode())
    lines = ["ROM_SHA256=" + score.sha(rom), "ARES_SHA256=" + "1"*64,
             head + ",11223344,792576,3,8,1"]
    for t in range(3):
        for k in range(6):
            m = (k+2*t) % 6
            w = m+7
            for j in range(8):
                for z in range(2):
                    f, i = (j+t+z)&1, (j+t)%8
                    lines.append(f"WFOUR,R,{t},{m},{f},{i},1,2,3,80,15,85,15,100,792576,0,"
                                 f"5,000f0305,5,{f*8+i:08x},{8*w},{3 if w<9 else 2},"
                                 f"{18 if w==7 else 12},0,b,c")
    lines.append("WFOUR,DONE,5,1,288,6,43")
    log.write_text("\n".join(lines))
    assert score.check(log,rom)["checked_i32"] == 884736
    for index, value in [(11,99), (14,792512), (16,6), (17,"000f0405"), (19,"bad1"),
                         (20,64), (21,2), (22,12), (23,17), (24,"f"), (25,"d")]:
        bad = lines.copy()
        fields = bad[3].split(",")
        fields[index] = str(value)
        bad[3] = ",".join(fields)
        log.write_text("\n".join(bad))
        with pytest.raises(AssertionError):
            score.check(log,rom)


def test_taper_and_diagnostic_are_distinct_protocols(tmp_path):
    import pytest
    from benchmarks.n64.l1_w4_probe import score_l1w4 as score
    rom, log = tmp_path/"fixture.z64", tmp_path/"guest.log"
    for v, n in [(6,3), (7,9), (8,3), (9,3), (10,3), (11,3)]:
        head = f"WFOUR,START,{v},E3fix-ceea59df," + "b"*64
        rom.write_bytes(head.encode() + (b"c"*64 if v>=9 else b"") + (b"d"*64 if v>=10 else b"") + (b"e"*64 if v==11 else b""))
        lines = ["T64RUNNER,SESSION,id=test", "ROM_SHA256=" + score.sha(rom),
                 head + f",11223344,792576,{n},8,1"]
        if v >= 8:
            lines.append("WFOUR,GUARD,7")
        if v >= 9:
            lines.append("WFOUR,CHAIN,"+"c"*64)
        if v==10:
            lines.append("WFOUR,WIDE,"+"d"*64+",12345678")
        if v==11:
            lines.append("WFOUR,CORR,"+"d"*64+","+"e"*64+",7")
        for t in range(n):
            for k in range(6):
                m = (k+2*t) % 6
                plan = ("56,2,18","56,3,18","96,2,12","96,2,13","96,2,18","64,2,18")[m]
                if v>=10:
                    plan=f"96,2,{12 + (m>=3)}"
                for j in range(8):
                    for z in range(2):
                        f, i = (j+t+z)&1, (j+t)%8
                        if v==10:
                            pair="7,9" if m%3 else "0,0"
                            lines.append(f"WFOUR,F128,{t},{m},{f},{i},{pair}")
                        if v>=9:
                            adjustment=32 if v==11 and m%3 else 0
                            lines.append(f"WFOUR,MIX,{t},{m},{f},{i},1,{f*8+i+1+adjustment:08x}")
                        lines.append(f"WFOUR,R,{t},{m},{f},{i},1,2,3,80,15,110,15,125,792576,0,"
                                     f"5,000f0305,5,{f*8+i:08x},{plan},0,9,8")
        lines.append(f"WFOUR,DONE,{v},1,{n*96},1,43")
        log.write_text("\n".join(lines))
        result = score.check(log,rom,console_session="test")
        assert result["trials"] == n*96
        assert ("diagnostic" in result) == (v == 7)
        if v<10:
            assert "exact-96-24-8-last" in result["modes"]
        assert ("guard" in result) == (v>=8)
        if v >= 9:
            assert result["checked_float_chain"]==442368 and result["chain"]=="c"*64
            for corrupt in ["WFOUR,MIX,0,0,0,0,1,00000001","WFOUR,CHAIN,"+"c"*64]:
                log.write_text("\n".join(lines).replace(corrupt,corrupt[:-1]+"f",1))
                with pytest.raises(AssertionError):
                    score.check(log,rom,console_session="test")
        if v >= 8:
            assert result["checks"] == (3600 if v>=10 else 48*(18+18+12+13+18+18))
            log.write_text("\n".join(lines).replace("GUARD,7","GUARD,3"))
            with pytest.raises(AssertionError):
                score.check(log,rom,console_session="test")
        if v==11:
            assert result["corrected_f32"]==98304 and result["patch_shift"]==7
            for src,dst in [("d"*64,"a"*64),("e"*64,"a"*64),("e"*64+",7","e"*64+",0"),
                            ("WFOUR,MIX,0,1,0,0,1,00000021","WFOUR,MIX,0,1,0,0,1,00000001")]:
                bad="\n".join(lines).replace(src,dst,1)
                assert bad!="\n".join(lines)
                log.write_text(bad)
                with pytest.raises(AssertionError):
                    score.check(log,rom,console_session="test")
        if v==10:
            assert result['refine']=='d'*64
            assert result['refine_i32']==294912 and result['refine_f32']==196608
            assert result['refine_macs']==393216 and result['refine_bytes']==99072
            for src,dst in [("0,0,0,0,0,0","0,0,0,0,0,1"),("7,9","7,0"),("7,9","7,90"),
                            ("d"*64,"e"*64),("F128,0,2","F128,0,1")]:
                bad="\n".join(lines).replace(src,dst,1)
                assert bad!="\n".join(lines)
                log.write_text(bad)
                with pytest.raises(AssertionError):
                    score.check(log,rom,console_session="test")
        row = next(i for i,s in enumerate(lines) if ",96,2,13," in s)
        lines[row] = lines[row].replace(",96,2,13,",",96,2,12,")
        log.write_text("\n".join(lines))
        with pytest.raises(AssertionError):
            score.check(log,rom,console_session="test")


def test_guard_permutation_and_issue():
    from codesign.event_sim.rsp_pipe import parse_listing, simulate
    import pytest
    source = bytearray((i*29+17)&255 for i in range(8256))
    digest = g.digest_prefixes(source)[0]
    # A single substitution cannot disappear after a suffix composed
    # entirely of byte-wise additions and XORs, both permutations.
    for x in range(256):
        assert len({(x+y)&255 for y in range(256)}) == 256
        assert len({x^y for y in range(256)}) == 256
    for i in (0,7,8,15,1023,1024,1031,1032,8255):
        for bit in range(8):
            source[i] ^= 1<<bit
            other = g.digest_prefixes(source)[0]
            assert [j for j in range(8) if digest[j]!=other[j]] == [i%8]
            source[i] ^= 1<<bit
    seq = g.digest_prefixes(source*17)
    assert seq[16] == seq[0] == digest
    with pytest.raises(ValueError):
        g.digest_prefixes(source[:-1])
    for fast,budget in [(False,699),(True,571)]:
        p = parse_listing(g.issue(fast,guard=True))
        assert sum(t.op=="vnop" for t in p)==4
        assert sum(t.op in ("vxor","vaddc") and t.operands[0]=="$v30" for t in p)==32
        sim = simulate(p,repeat=4)
        assert sim.cycles == budget and sim.stalls == {"taken_branch":3}


def test_dual_unsigned_max_and_split_half_join():
    import itertools
    sentinel = 0x8000000080000000
    rng = random.Random(210139)
    endpoints = [0, 1, 0x3f800000, 0x7f7fffff, 0x80000000, 0xff7fffff]
    patterns = list(itertools.product(endpoints, repeat=4))
    patterns.extend(tuple(rng.getrandbits(32) for _ in range(4)) for _ in range(4096))
    for a,b,c,d in patterns:
        x = (a<<32 | b) & ~sentinel
        y = (c<<32 | d) & ~sentinel
        cmp = ((x|sentinel)-y) & sentinel
        keep = cmp-(cmp>>31)
        v = y ^ ((x^y)&keep)
        assert (v>>32, v&0xffffffff) == (max(x>>32,y>>32),max(x&0xffffffff,y&0xffffffff))
        mask = 0x0000ffff0000ffff
        # hi and lo are four big-endian lanes each, with independent words.
        hi = a<<32 | b
        lo = c<<32 | d
        even = (hi&~mask)|((lo>>16)&mask)
        odd = ((hi&mask)<<16)|(lo&mask)
        assert (even>>32, odd>>32, even&0xffffffff, odd&0xffffffff) == tuple(
            (((hi>>i)&65535)<<16)|((lo>>i)&65535) for i in (48,32,16,0))

def test_activation_matches_binary32_reference():
    import numpy as np
    from trainer_core.l1 import decoder
    rng = np.random.default_rng(29)
    gate=rng.uniform(-100,100,size=1000).astype("f4")
    up=rng.standard_normal(len(gate)).astype("f4")
    x=decoder.silu_product(gate,up,True)
    assert x.astype(">f4").tobytes() == b"".join(struct.pack(">f",g.chain_activation(float(a),float(b)))
                                                 for a,b in zip(gate,up))


def test_rectangular_refinements_use_the_same_integer_arithmetic():
    import pytest
    rng=random.Random(22841)
    for out_dim, in_dim in ((128,512),(512,128)):
        x=[rng.randrange(-8191,8192) for _ in range(in_dim)]
        groups=in_dim//64
        # Deliberately include signed nibbles, both exponent bits, nonuniform
        # scales and outputs crossing lane, stripe and input-group boundaries.
        for e in (0,1):
            data=rng.randbytes(32768)
            factors=[rng.randrange(1,4100) for _ in range(128)]
            blob=bytes([e])+data+struct.pack(">128H",*factors)
            panel, ref=g.matrix_ops(blob,out_dim,in_dim)
            assert len(panel)==32*1032
            actual=[0]*out_dim
            for r in range(out_dim):
                for k in range(groups):
                    base=(r//32*groups+k)*1032
                    a=base+r%32//8*256+r%8
                    dot=0
                    for p in range(32):
                        b=panel[a+p*8]
                        c=k*64+2*p
                        dot+=((b&15)-8)*x[c]+((b>>4)-8)*x[c+1]
                    scale,=struct.unpack_from(">H",panel,base+1024+2*(r%32//8))
                    assert scale==factors[k*(out_dim//8)+r//8] << e
                    actual[r]+=dot*scale//512
            assert actual==ref(x)
            with pytest.raises(AssertionError):
                g.matrix_ops(blob[1:],out_dim,in_dim)
            with pytest.raises(AssertionError):
                g.matrix_ops(blob,out_dim,256)

def test_runner_version_alignment():
    """A supported fixture version must be recognized by both observers."""
    import re
    from pathlib import Path
    base=Path(__file__).resolve().parent
    versions=set(map(int,re.findall(r'#define W4_VERSION "(\d+)"',(base/'main.c').read_text())))
    for source in (base.parent/'aggressive_core_probe/run_ares.py',
                   base.parents[2]/'scripts/run_l1_panel_physical.py'):
        gate=next(x for x in source.read_text().splitlines() if 'WFOUR,' in x and 'range(1, ' in x)
        assert versions==set(range(1,int(re.search(r'range\(1, (\d+)\)',gate)[1])))
