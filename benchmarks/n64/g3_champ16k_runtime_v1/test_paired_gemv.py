"""Exact tile packing and complete MoE record bounds for opt-in GEMV."""
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from benchmarks.n64.g3_champ16k_runtime_v1.pack_paired_gemv import pack_matrix, pack_core
from codesign.rsp_superopt.search.paired_gemv import pack_tile
from scripts import x5v6_moe as moe


def test_matrix():
    for rows, cols in ((32, 64), (64, 128), (96, 192)):
        raw = random.Random(rows + cols).randbytes(rows * cols // 2)
        packed = pack_matrix(raw, rows, cols)
        for g in range(cols // 64):
            for tile in range(rows // 32):
                off = (g * (rows // 32) + tile) * 1024
                assert packed[off:off + 1024] == pack_tile(raw[off:off + 1024])
    for rows, cols in ((31, 64), (32, 65), (0, 64)):
        try:
            pack_matrix(b'', rows, cols)
        except ValueError:
            pass
        else:
            raise AssertionError((rows, cols))


def test_moe_core():
    rng = random.Random(19)
    width, experts = 64, 1
    shapes = {'first': (64, 64), 'second': (32, 128)}
    shared = bytearray(b'T64X5G02' + (2).to_bytes(4, 'big') + bytes(52))
    for layer in range(2):
        off = len(shared)
        for rows, cols in shapes.values():
            shared.extend(rng.randbytes(rows * cols // 2))
            shared.extend(rng.randbytes(rows // 8 * (cols // 64) * 2))
            shared.extend(bytes((-len(shared)) % 64))
        n = len(shared) - off
        shared[16 + layer * 8:24 + layer * 8] = off.to_bytes(4, 'big') + n.to_bytes(4, 'big')
    bank = moe.synth_experts_aligned(123, 2, experts, width)
    raw = moe.make_group(bytes(shared), bank, experts, width)
    packed = pack_core(raw, shapes, experts, width, moe)
    assert len(raw) == len(packed)
    for ent in moe.validate_group(packed, experts, width):
        for off in (ent['shared_off'], ent['expert_off']):
            assert packed[off:off + 1024] == pack_tile(raw[off:off + 1024])
    assert packed[:64] == raw[:64]


if __name__ == '__main__':
    test_matrix()
    test_moe_core()
    print('paired matrix and MoE record packing: PASS')
