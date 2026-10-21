#!/usr/bin/env python3
"""SOL11 task-local fusion tool. Input each: 512x512 INT4 packed codes (131072 B)
then 1024 B of BE u16 Q15 scales, existing Tensor64 tile format.
Output: one 1024x512 INT4 packed GEMV matrix, K rows followed by V rows.
No repository or console access. Inspect caller's model/export precision separately.
"""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path

GROUPS = 8
ROWS = 512
CODE_GROUP_BYTES = (ROWS // 8) * 256   # 16,384
SCALE_GROUP_BYTES = (ROWS // 8) * 2    # 128
CODE_BYTES = CODE_GROUP_BYTES * GROUPS
SCALE_BYTES = SCALE_GROUP_BYTES * GROUPS
INPUT_BYTES = CODE_BYTES + SCALE_BYTES

def fuse(k: bytes, v: bytes) -> bytes:
    if len(k) != INPUT_BYTES or len(v) != INPUT_BYTES:
        raise ValueError(f"each 512x512 source must be {INPUT_BYTES} B")
    # Under t64_mat_get_code the *column group* is outermost:
    # fused[g] = K[g][rows 0..511] ++ V[g][rows 512..1023].
    codes = bytearray()
    scales = bytearray()
    for g in range(GROUPS):
        c = g * CODE_GROUP_BYTES
        s = CODE_BYTES + g * SCALE_GROUP_BYTES
        codes += k[c:c + CODE_GROUP_BYTES] + v[c:c + CODE_GROUP_BYTES]
        scales += k[s:s + SCALE_GROUP_BYTES] + v[s:s + SCALE_GROUP_BYTES]
    return bytes(codes + scales)

def split(f: bytes) -> tuple[bytes, bytes]:
    if len(f) != 2 * INPUT_BYTES:
        raise ValueError("fused size mismatch")
    kc, vc, ks, vs = bytearray(), bytearray(), bytearray(), bytearray()
    for g in range(GROUPS):
        start = g * 2 * CODE_GROUP_BYTES
        kc += f[start:start + CODE_GROUP_BYTES]
        vc += f[start + CODE_GROUP_BYTES:start + 2 * CODE_GROUP_BYTES]
        start_s = 2 * CODE_BYTES + g * 2 * SCALE_GROUP_BYTES
        ks += f[start_s:start_s + SCALE_GROUP_BYTES]
        vs += f[start_s + SCALE_GROUP_BYTES:start_s + 2 * SCALE_GROUP_BYTES]
    return bytes(kc + ks), bytes(vc + vs)

def self_test() -> None:
    k = bytes((i * 37 + 11) & 255 for i in range(INPUT_BYTES))
    v = bytes((i * 67 + 19) & 255 for i in range(INPUT_BYTES))
    f = fuse(k, v)
    assert len(f) == 264192
    assert split(f) == (k, v)
    # Verify the existing t64_mat_get_code index contract at every boundary.
    def get_code(buf: bytes, rows: int, row: int, col: int) -> int:
        t = (col // 64) * (rows // 8) + row // 8
        p = t * 256 + ((col % 64) // 4) * 16 + (row % 8) * 2
        word = (buf[p] << 8) | buf[p + 1]
        return ((word >> (4 * (col % 4))) & 15) - 8
    for row in range(1024):
        for col in (0, 1, 63, 64, 127, 255, 511):
            original = k if row < 512 else v
            assert get_code(f, 1024, row, col) == get_code(original, 512, row % 512, col)
    # And verify the scale_q15 tile index contract.
    for row in (0, 7, 8, 127, 511, 512, 519, 520, 1023):
        for group in range(8):
            original = k if row < 512 else v
            src = CODE_BYTES + 2 * (group * (512 // 8) + (row % 512) // 8)
            dst = 2 * CODE_BYTES + 2 * (group * (1024 // 8) + row // 8)
            assert f[dst:dst+2] == original[src:src+2]
    print("SOL11 fusion packer: host self-test PASS (size, roundtrip, nibble indices, scales)")

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--k", type=Path)
    p.add_argument("--v", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.self_test:
        self_test()
    if a.k or a.v or a.out:
        if not (a.k and a.v and a.out):
            p.error("all of --k, --v and --out are required")
        packed = fuse(a.k.read_bytes(), a.v.read_bytes())
        a.out.write_bytes(packed)
        print("SOL11 fused pack bytes:",len(packed),"sha256:",hashlib.sha256(packed).hexdigest())
if __name__ == "__main__":
    main()
