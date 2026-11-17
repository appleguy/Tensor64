"""Reader for LFM3 top-k KD .bin shards: per doc <II li,n><id utf8><ids i32[n]><top_ids i32[n,k]><lp f16[n,k]>."""
import struct
import numpy as np


def read_bin(path, k=32):
    """-> {doc_id: (ids[n], top_ids[n,k], lp[n,k])}"""
    d = open(path, 'rb').read()
    o = 0
    r = {}
    while o < len(d):
        li, n = struct.unpack_from('<II', d, o); o += 8
        i = d[o:o + li].decode(); o += li
        ids = np.frombuffer(d, np.int32, n, o); o += 4 * n
        ti = np.frombuffer(d, np.int32, n * k, o).reshape(n, k); o += 4 * n * k
        lp = np.frombuffer(d, np.float16, n * k, o).reshape(n, k); o += 2 * n * k
        r[i] = (ids, ti, lp)
    return r


def write_bin(path, recs, k=32):
    """recs: {doc_id: (ids, top_ids, lp)}; used by tests."""
    with open(path, 'wb') as f:
        for i, (ids, ti, lp) in recs.items():
            b = i.encode()
            f.write(struct.pack('<II', len(b), len(ids)) + b)
            f.write(np.asarray(ids, np.int32).tobytes() + np.asarray(ti, np.int32).tobytes()
                    + np.asarray(lp, np.float16).tobytes())
