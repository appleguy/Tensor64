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
