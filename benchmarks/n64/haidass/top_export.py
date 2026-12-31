#!/usr/bin/env python3
"""haidass-fixed4-n64.bin from haidass-fixed3-n64.bin: every block unchanged but
the first-pass ones (the table's last 144), which gain the two-bit error of four
columns for their 256 rows (top_query.h, TOP4_TAIL), and the header sector,
which names the columns and their factors. Runs on flux; the input is only read.

    top_export.py
"""
import pathlib
import subprocess

HERE = pathlib.Path(__file__).resolve().parent
BIG = "/mnt/d/t64/haidass-n64-20261230"
MAIN = """
import struct, subprocess
# The columns that are most often among a state's four largest, fitted on every
# second prompt of the recorded states. LAMBDA: score units for one logit at a
# peak of 1, the fit over these first-pass blocks (miss/adapt.log).
COLUMNS, LAMBDA = (335, 499, 134, 24), 13597.4727
old = np.memmap(BIG + '/haidass-fixed3-n64.bin', np.uint8, 'r')
assert old[:4].tobytes() == b'HDF1'
n = struct.unpack('>I', old[4:8].tobytes())[0]
table = bytearray(old[512:512 + 32 * n].tobytes())
codes, scales = read_rows(BIG + '/haidass-fixed3-n64.bin', '>')
top, s8, m, unit = quantize(codes, scales)
packets = pack4(top.reshape(-1, 16, WIDTH), s8.reshape(-1, 16, 32),
                m.reshape(-1, 16, 2)).reshape(-1, PACKET)
entries = [struct.unpack_from('>16siIII', table, 32 * (n - 144 + c)) for c in range(144)]
end = entries[0][2]
for c, e in enumerate(entries):
    assert e[0].rstrip(bytes(1)) == b'out_top2' and e[2] == end + 82 * c and e[3] == PACKET
    assert np.array_equal(old[e[2] * 512:e[2] * 512 + PACKET], packets[c])
assert len(old) == (end + 144 * 82) * 512
tail = np.zeros((len(COLUMNS), ROWS), np.int8)
factors = []
for k, j in enumerate(COLUMNS):
    step = s8[:, j // 16].astype(np.float64) * unit[:, j // 256]
    hat = (16.0 * top[:, j] - 24.5) * step
    resid = ((codes[:, j] - hat) * scales.astype(np.float64)).astype(np.float32)
    q = float(np.abs(resid).max()) / 127
    tail[k] = np.clip(np.rint(resid / np.float32(q)), -127, 127)
    factors.append(LAMBDA * q * 256)
for c in range(144):
    struct.pack_into('>II', table, 32 * (n - 144 + c) + 20, end + 84 * c, PACKET + 1024)
header = b'HDF1' + struct.pack('>I4s4I4f', n, b'COLS', *COLUMNS, *factors)
first = 1 + (32 * n + 511) // 512
with open(BIG + '/haidass-fixed4-n64.bin', 'xb') as out:
    out.write(header + bytes(512 - len(header)))
    out.write(table + bytes(-len(table) % 512))
    assert out.tell() == first * 512
    out.write(old[first * 512:end * 512])
    for c in range(144):
        out.write(packets[c].tobytes())
        out.write(tail[:, 256 * c:256 * c + 256].tobytes())
    assert out.tell() == (end + 144 * 84) * 512
print('factors', factors, 'sectors', end + 144 * 84)
subprocess.run(['zhash', BIG + '/haidass-fixed4-n64.bin'], check=True)
"""
code = (HERE / "top_pack.py").read_text().split('if __name__ == "__main__":')[0]
subprocess.run(["fleet-ssh", "flux", f"{BIG.replace('haidass-n64-20261230', 'lmeval-20261226')}/venv/bin/python -B -"],
               input=code + f"BIG = {BIG!r}\n" + MAIN, text=True, check=True)
