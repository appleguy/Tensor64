#!/usr/bin/env python3
"""haidass-fixed2-n64.bin: the console file's blocks unchanged, then the
first-pass blocks (ids HD_BLOCKS + c, contiguous, 82 sectors each) made from its
own 8-bit output rows. Runs on flux; the console file is only read.

    top_export.py
"""
import pathlib
import subprocess

HERE = pathlib.Path(__file__).resolve().parent
BIG = "/mnt/d/t64/haidass-n64-20261230"
MAIN = """
import struct, subprocess
old = np.memmap(BIG + '/haidass-fixed-n64.bin', np.uint8, 'r')
assert old[:4].tobytes() == b'HDF1'
n = struct.unpack('>I', old[4:8].tobytes())[0]
assert n == 5961
total = n + 144
first, new_first = 1 + (32 * n + 511) // 512, 1 + (32 * total + 511) // 512
table = bytearray(old[512:512 + 32 * n].tobytes())
for i in range(n):
    sector = struct.unpack_from('>I', table, 32 * i + 20)[0]
    if sector:
        struct.pack_into('>I', table, 32 * i + 20, sector + new_first - first)
top = pack(*read_rows(BIG + '/haidass-fixed-n64.bin', '>'))
assert top.shape == (144, 41984)
end = len(old) // 512 + new_first - first
for c in range(144):
    table += struct.pack('>16siIII', b'out_top2', -1, end + 82 * c, 41984, 0)
with open(BIG + '/haidass-fixed2-n64.bin', 'xb') as out:
    out.write(b'HDF1' + struct.pack('>I', total) + bytes(504))
    out.write(table + bytes(-len(table) % 512))
    assert out.tell() == new_first * 512
    out.write(old[first * 512:])
    assert out.tell() == end * 512
    out.write(top.tobytes())
print('first_top_sector', end, 'top_sectors', 144 * 82, 'sectors', end + 144 * 82)
subprocess.run(['zhash', BIG + '/haidass-fixed2-n64.bin'], check=True)
"""
code = (HERE / "top_pack.py").read_text().split('if __name__ == "__main__":')[0]
subprocess.run(["fleet-ssh", "flux", f"{BIG.replace('haidass-n64-20261230', 'lmeval-20261226')}/venv/bin/python -B -"],
               input=code + f"BIG = {BIG!r}\n" + MAIN, text=True, check=True)
