#!/usr/bin/env python3
"""rows8.py IMAGEDIR OUTDIR: the same packed image with 8-bit Engram table rows (OUTDIR must be new).

Row: a big-endian binary16 scale, then one signed byte per value; value = code * scale, exact in binary32. 15 rows of
32 values (34 B) or 7 rows of 64 (66 B) to a 512-byte sector (the rest is zero), so no row crosses a sector and a lookup stays one sector read.
Scale = max|row| / 127 rounded up to binary16, so nothing clips: the rule of tensor64-engram's quant_table.py, whose
scoring found no loss from it (specialists/engram/REPORT.md section 5)."""
import hashlib, json, shutil, sys
from pathlib import Path
import numpy as np

def sectors(x):
    """x: [n, width] binary32 -> [ceil(n / PER), 512] bytes, PER = 512 // (2 + width)"""
    ROW = 2 + x.shape[1]
    PER = 512 // ROW
    want = np.abs(x).max(axis=1) / np.float32(127)
    s = want.astype(np.float16)
    low = s.astype(np.float32) < want
    s[low] = np.nextafter(s[low], np.float16(np.inf))
    sf = s.astype(np.float32)[:, None]
    q = np.rint(np.divide(x, sf, out=np.zeros_like(x), where=sf > 0))
    assert np.isfinite(sf).all() and np.abs(q).max(initial=0) <= 127
    rec = np.zeros(((len(x) + PER - 1) // PER * PER, ROW), np.uint8)
    rec[:len(x), :2] = s.astype('>f2').view(np.uint8).reshape(-1, 2)
    rec[:len(x), 2:] = q.astype(np.int8).view(np.uint8)
    out = np.zeros((len(rec) // PER, 512), np.uint8)
    out[:, :PER * ROW] = rec.reshape(len(out), PER * ROW)
    return out


def main(src, dst):
    src, dst = Path(src), Path(dst)
    man = json.load(open(src / 'manifest.json'))
    if 'engram_row_bytes' in man:
        raise SystemExit(f'{src} already has {man["engram_row_bytes"]}-byte rows')
    dst.mkdir(parents=True)
    for f in ('cart.bin', 'resident.bin'):
        shutil.copyfile(src / f, dst / f)
    width = man.get('engram_width', 32) * (2 if man.get('site2') == 2 else 1)     # values in a table row
    ROW, PER = 2 + width, 512 // (2 + width)
    a = np.memmap(src / 'engram_rows.bin', '>f2', 'r').reshape(-1, width)
    h = hashlib.sha256()
    with open(dst / 'engram_rows.bin', 'wb') as out:
        for i in range(0, len(a), PER << 15):                # a whole number of sectors at a time
            b = sectors(np.asarray(a[i:i + (PER << 15)], np.float32))
            b.tofile(out)
            h.update(b)
    man['files']['engram_rows.bin'] = dict(bytes=(dst / 'engram_rows.bin').stat().st_size, sha256=h.hexdigest())
    man['engram_row_bytes'] = ROW
    (dst / 'manifest.json').write_text(json.dumps(man, indent=1) + '\n')
    print(f'{len(a)} rows -> {man["files"]["engram_rows.bin"]["bytes"]} bytes, sha256 {h.hexdigest()}')


if __name__ == '__main__':
    main(*sys.argv[1:])
