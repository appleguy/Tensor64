"""Read only GGUF directory metadata, using the verified Flux snapshot."""
from pathlib import Path
import struct,sys,json
p=Path(sys.argv[1])
assert p.resolve().name==sys.argv[2]
f=p.open("rb")
def num(fmt):
    return struct.unpack("<"+fmt,f.read(struct.calcsize("<"+fmt)))[0]
def string():
    return f.read(num("Q"))
def skip(t,n=1):
    if t==8:
        for _ in range(n):
            f.seek(num("Q"),1)
    elif t==9:
        for _ in range(n):
            skip(num("I"),num("Q"))
    else:
        f.seek(n*(1,1,2,2,4,4,4,1,0,0,8,8,8)[t],1)
assert f.read(4)==b"GGUF" and num("I")==3
count,fields=num("Q"),num("Q")
align=32
for _ in range(fields):
    k,t=string(),num("I")
    if k==b"general.alignment":
        assert t==4
        align=num("I")
    else:
        skip(t)
for _ in range(count):
    name=string()
    dims=[num("Q") for _ in range(num("I"))]
    kind,base=num("I"),num("Q")
    if name==b"blk.0.attn_q.weight":
        result=dict(name=name.decode(),dims=dims,kind=kind,relative=base)
result["offset"]=result["relative"]+(f.tell()+align-1)//align*align
result["file_bytes"]=p.stat().st_size
print(json.dumps(result))
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
