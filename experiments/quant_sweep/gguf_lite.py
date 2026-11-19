#!/usr/bin/env python3
"""Minimal GGUF reader (no deps): tensor table + F32/F16/BF16 data. Used by expert_quants.py.
  gguf_lite.py FILE.gguf   -> per-tensor type/shape/bytes and total bits per weight."""
import struct, sys
import numpy as np

TYPES = {0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 6: 'Q5_0', 7: 'Q5_1', 8: 'Q8_0', 9: 'Q8_1', 10: 'Q2_K',
         11: 'Q3_K', 12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 15: 'Q8_K', 16: 'IQ2_XXS', 17: 'IQ2_XS', 18: 'IQ3_XXS',
         19: 'IQ1_S', 20: 'IQ4_NL', 21: 'IQ3_S', 22: 'IQ2_S', 23: 'IQ4_XS', 24: 'I8', 25: 'I16', 26: 'I32',
         27: 'I64', 28: 'F64', 29: 'IQ1_M', 30: 'BF16', 34: 'TQ1_0', 35: 'TQ2_0'}
# (block elements, block bytes)
BLK = {'F32': (1, 4), 'F16': (1, 2), 'BF16': (1, 2), 'Q4_0': (32, 18), 'Q4_1': (32, 20), 'Q5_0': (32, 22),
       'Q5_1': (32, 24), 'Q8_0': (32, 34), 'Q2_K': (256, 84), 'Q3_K': (256, 110), 'Q4_K': (256, 144),
       'Q5_K': (256, 176), 'Q6_K': (256, 210), 'IQ4_NL': (32, 18), 'IQ4_XS': (256, 136), 'IQ3_S': (256, 110),
       'IQ3_XXS': (256, 98), 'IQ2_S': (256, 82), 'IQ2_XS': (256, 74), 'IQ2_XXS': (256, 66),
       'TQ1_0': (256, 54), 'TQ2_0': (256, 66), 'IQ1_S': (256, 50), 'IQ1_M': (256, 56)}
SCALAR = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}


def _val(f, t):
    if t in SCALAR:
        fmt = '<' + SCALAR[t]
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
    if t == 8:
        n = struct.unpack('<Q', f.read(8))[0]
        return f.read(n).decode('utf8', 'replace')
    if t == 9:
        et, n = struct.unpack('<IQ', f.read(12))
        return [_val(f, et) for _ in range(n)] if et != 8 else [_val(f, et) for _ in range(n)]
    raise ValueError(t)


class GGUF:
    def __init__(self, path):
        self.path = path
        f = open(path, 'rb')
        assert f.read(4) == b'GGUF'
        ver, nt, nkv = struct.unpack('<IQQ', f.read(20))
        self.kv = {}
        for _ in range(nkv):
            n = struct.unpack('<Q', f.read(8))[0]
            k = f.read(n).decode()
            t = struct.unpack('<I', f.read(4))[0]
            self.kv[k] = _val(f, t)
        self.tensors = {}
        for _ in range(nt):
            n = struct.unpack('<Q', f.read(8))[0]
            name = f.read(n).decode()
            nd = struct.unpack('<I', f.read(4))[0]
            dims = struct.unpack('<' + 'Q' * nd, f.read(8 * nd))
            ty, off = struct.unpack('<IQ', f.read(12))
            self.tensors[name] = dict(dims=dims, type=TYPES[ty], offset=off)
        al = self.kv.get('general.alignment', 32)
        self.data0 = (f.tell() + al - 1) // al * al
        f.close()
        for t in self.tensors.values():
            n = int(np.prod(t['dims']))
            be, bb = BLK[t['type']]
            t['n'] = n
            t['bytes'] = n // be * bb

    def read(self, name):
        """F32/F16/BF16 tensors only -> float32 array with numpy shape reversed(dims)."""
        t = self.tensors[name]
        with open(self.path, 'rb') as f:
            f.seek(self.data0 + t['offset'])
            raw = f.read(t['bytes'])
        shape = tuple(reversed(t['dims']))
        if t['type'] == 'F32':
            a = np.frombuffer(raw, '<f4')
        elif t['type'] == 'F16':
            a = np.frombuffer(raw, '<f2').astype(np.float32)
        elif t['type'] == 'BF16':
            a = (np.frombuffer(raw, '<u2').astype(np.uint32) << 16).view(np.float32)
        else:
            raise ValueError(t['type'])
        return a.reshape(shape)


if __name__ == '__main__':
    g = GGUF(sys.argv[1])
    tot = {}
    for n, t in g.tensors.items():
        tot.setdefault(t['type'], [0, 0, 0])
        tot[t['type']][0] += 1; tot[t['type']][1] += t['n']; tot[t['type']][2] += t['bytes']
        if '-v' in sys.argv:
            print(n, t['type'], t['dims'], t['bytes'])
    mat = sum(t['n'] for t in g.tensors.values() if len(t['dims']) >= 2)
    matb = sum(t['bytes'] for t in g.tensors.values() if len(t['dims']) >= 2)
    allb = sum(t['bytes'] for t in g.tensors.values())
    print({k: v for k, v in tot.items()})
    print(f'file {g.path.split("/")[-1]} tensors {len(g.tensors)} matrix_params {mat} matrix_bytes {matb} '
          f'all_tensor_bytes {allb} bpw_matrix {matb*8/mat:.3f}')
