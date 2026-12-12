"""Materialize the on-cartridge fixture from V3 decoder captures on a host.

Big endian. Every record has Q, Q scale, half K/V scales, K and V rows,
then independent QK, coefficient, coefficient scale, AV and final output.
A generator bug in the final float computation fails against the captured decoder.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from trainer_core.l1 import quant

RECORD = 19728
WINDOWS = "1bd40fafb22068b5c9570d5f62d409bf71b83638d702c75153ede408c64ea694"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def encode(q, qs, ks, vs, k, v, expected=None):
    assert q.shape == (2,64) and qs.shape == (2,)
    assert ks.shape == vs.shape == (128,) and k.shape == v.shape == (128,64)
    assert np.all(np.abs(q.astype("i4")) <= 8191)
    for s in (qs, ks, vs):
        assert np.all(np.isfinite(s) & (s > 0))
    dots = q.astype("i4") @ k.astype("i4").T
    sc = (dots.astype("f4") * qs[:,None]) * ks.astype("f4") * np.float32(0.125)
    prob = quant.expf(sc - sc.max(axis=1,keepdims=True))
    coef = prob / quant.seq_sum(prob, axis=1)[:,None] * vs.astype("f4")
    ws = np.maximum(coef.max(axis=1) / np.float32(32767), np.float32(1e-12))
    a = np.rint(coef/ws[:,None]).clip(0,32767).astype("i2")
    av = a.astype("i4") @ v.astype("i4")
    out = av.astype("f4") * ws[:,None]
    assert np.all(np.isfinite(out))
    if expected is not None:
        assert out.astype(">f4").tobytes() == expected
    blob = b"".join(np.asarray(x, dtype=t).tobytes() for x,t in (
        (q,">i2"),(qs,">f4"),(ks,">f2"),(vs,">f2"),(k,"i1"),(v,"i1"),
        (dots,">i4"),(a,">i2"),(ws,">f4"),(av,">i4"),(out,">f4")))
    assert len(blob) == RECORD
    return blob


def live_signature(data,n,group):
    """Q held fixed, K/V prefix. Hash both coefficients, scales and final outputs in order."""
    h = 2166136261
    for head in range(4):
        j = (4*group+head)*RECORD
        def get(off,dtype,m):
            return np.frombuffer(data,dtype,m,j+off).astype(np.dtype(dtype).newbyteorder("="))
        q = get(0,">i2",128).reshape(2,64)
        qs = get(256,">f4",2)
        ks = get(264,">f2",n).astype("f4")
        vs = get(520,">f2",n).astype("f4")
        k = get(776,"i1",n*64).reshape(n,64)
        v = get(8968,"i1",n*64).reshape(n,64)
        dots = q.astype("i4") @ k.astype("i4").T
        np.testing.assert_array_equal(dots, get(17160,">i4",256).reshape(2,128)[:,:n])
        sc = (dots.astype("f4")*qs[:,None])*ks*np.float32(0.125)
        prob = quant.expf(sc - sc.max(axis=1,keepdims=True))
        coef = prob / quant.seq_sum(prob,axis=1)[:,None] * vs
        ws = np.maximum(coef.max(axis=1)/np.float32(32767),np.float32(1e-12))
        a = np.zeros((2,128),dtype="i2")
        a[:,:n] = np.rint(coef/ws[:,None]).clip(0,32767).astype("i2")
        av = a[:,:n].astype("i4") @ v.astype("i4")
        out = av.astype("f4") * ws[:,None]
        assert np.all(np.isfinite(out))
        if n==128:
            assert out.astype(">f4").tobytes()==data[j+RECORD-512:j+RECORD]
        for x,t in ((a,">i2"),(ws,">f4"),(out,">f4")):
            for b in x.astype(t).tobytes():
                h=((h^b)*16777619)&0xffffffff
    return f"{h:08x}"


def live_pin(data):
    return sha("".join(live_signature(data,n,(n-1)%4) for n in range(1,129)).encode())


def capture(r):
    b = base64.b64decode(r["b64"],validate=True)
    assert sha(b) == r["sha"] and len(b) == 17672
    def read(offset,dtype,n):
        return np.frombuffer(b,dtype,n,offset).astype(np.dtype(dtype).newbyteorder("="))
    return encode(read(0,">i2",128).reshape(2,64), read(256,">f4",2),
                  read(264,">f2",128),read(520,">f2",128),
                  read(776,"i1",8192).reshape(128,64),
                  read(8968,"i1",8192).reshape(128,64),b[-512:])


def extremes():
    q = np.full((2,64),8191,dtype="i2")
    q[1] *= -1
    qs = np.repeat(np.float32(1/8192),2)
    s = np.ones(128, dtype="f2")
    k = np.full((128,64),-128,dtype="i1")
    v = k.copy()
    v[:,1::2] = 127
    # AV has identical coefficients, saturating neither the Q15 nor the i32 output.
    yield encode(q,qs,s,s,k,v)
    k[1::2] = 127
    # Large opposing scores force cutoff and alternating zero coefficients.
    yield encode(q,qs,s,s,k,v)
    # Opposite-signed cross terms and exact zero-value test.
    q[1,::2] = 8191
    v.fill(0)
    yield encode(q,qs,s,s,k,v)
    k.fill(0)
    v.fill(-128)
    s[::2] = np.float16(2**-14)
    yield encode(q,qs,s,s,k,v)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    a = p.parse_args()
    src = a.source.read_bytes()
    identity,*rows = [json.loads(t) for t in src.splitlines()]
    assert identity["event"]=="identity" and identity["windows"]==WINDOWS
    assert rows.pop()==dict(event="exit",count=12,status="completed")
    assert [(r["row"],r["call"],r["kv"]) for r in rows]==[
        (row,call,(i+j)%4) for j,row in enumerate((0,47))
        for i,call in enumerate((0,5,10,15,18,20))]
    b = b"".join(capture(r) for r in rows)+b"".join(extremes())
    assert len(b) == 16*RECORD
    a.out.mkdir()
    (a.out/"gqa.bin").write_bytes(b)
    h=2166136261
    for x in b:
        h = ((h ^ x)*16777619) & 0xffffffff
    (a.out/"fixture.h").write_text(f'#define SOURCE_SHA "{sha(src)}"\n'
                                 f'#define FIXTURE_SHA "{sha(b)}"\n'
                                 f'#define FIXTURE_FNV 0x{h:08x}u\n')
    print(json.dumps(dict(source=sha(src), identity=identity, sha=sha(b), n=len(b),
                          record=RECORD, fnv=f"{h:08x}")))


if __name__ == "__main__":
    main()
