"""On the publisher host, derive Q4 reference float words without exporting weights."""
import json
from pathlib import Path
import struct
import subprocess
import sys

up = sys.argv[1:] == ["up"]
expert = sys.argv[1:] == ["expert"]
if sys.argv[1:] and not (up or expert):
    raise ValueError("unknown gate/up oracle")
identity = ("54e6b1f74c22166aac69bbf134442ee1a336d2fe401b1beec9593be5c90f41af" if up else
            "3fa4a83810c44d89cef73b3d54e7d0aaad56da1571ebe6facf8bee2fea76d01b")
with Path("v8.bin").open("rb") as f:
    f.seek((104226 if up else 93324)*512)
    buf=f.read(28672)
if (len(buf)!=28672 or any(buf[28416:]) or
    subprocess.check_output(["zhash","-"],input=buf).split()[0].decode()!=identity):
    raise ValueError("unexpected publisher packet")


def f32(v):
    return struct.unpack(">f",struct.pack(">f",v))[0]


def dot(r):
    value=0.
    for slab in range(3):
        base=(slab*8+r//8)*1184
        lane=r%8
        pos=neg=0
        for j in range(256):
            i=slab*256+j
            x=(73*i+19)%253-126 if j else -127
            q=(buf[base+8*(j//2)+lane]>>(4*(j%2)))&15
            pos+=q*x*buf[base+1024+8*(j//32)+lane]
            neg+=x*buf[base+1088+8*(j//32)+lane]
        d,m=(struct.unpack_from(">e",buf,base+k+2*lane)[0] for k in (1152,1168))
        value=f32(value+f32(f32(d*f32(pos))-f32(m*f32(neg))))
    return struct.pack(">f",value).hex()


if expert:
    if subprocess.check_output(["zhash","v8.bin"]).split()[0].decode()!=(
            "bd8fae0b29570d3965a3b109dc3b1d9486c29f6ce03eecea3555b8edb510b32b"):
        raise ValueError("wrong packed image")
    words=[]
    with Path("v8.bin").open("rb") as f:
        for row in range(8):
            for base in (93324,104226):
                f.seek((base+56*row)*512)
                buf=f.read(28672)
                if len(buf)!=28672 or any(buf[28416:]):
                    raise ValueError("bad expert band")
                words.extend(dot(i) for i in range(64))
    print(json.dumps(words))
else:
    print(json.dumps([dot(i) for i in range(64)]))
