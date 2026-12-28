"""Linked comparison and exclusive D-cache address sensitivity, no timing model."""
from collections import Counter
import inspect
import json
import subprocess


# Q, scores, AV output, KV block zero and KV block one. Physical addresses.
LAYOUTS = {
    "kt": (0x32d00,0x30f00,0x31500,0x33940,0x53980),
    "qx": (0x5f0a00,0x5f1ac0,0x5efd00,0x15d3e0,0x0b9420),
}


def linked():
    import re
    import json
    import subprocess
    from pathlib import Path
    tools=Path.home()/".local/share/n64-toolchain/bin"
    def read(tool,*args):
        return subprocess.check_output([tools/("mips64-elf-"+tool),*args],text=True)
    a=Path("v6-attention-tiles-20261228/obj/v6_attention_tiles.elf")
    b=Path("v6-qkv-context-20261228/obj/v6_qkv_context.elf")
    # First confirm the standalone operands via their linked symbol table.
    # QX addresses are checked at launch and are visible in its linked audit.
    names=read("nm","-n",a)
    def address(key):
        return int(re.search(r"^([0-9a-f]+) \w "+key+"$",names,re.M)[1],16)&0x1fffffff
    low=address("arena")+64
    assert (address("query"),address("scores"),address("result"),low,low+131072+64)==LAYOUTS["kt"]
    def code(elf,f):
        out=read("objdump","-dz","--disassemble="+f,elf)
        parsed=re.findall(r"^([0-9a-f]+):\s+([0-9a-f]{8})\s+([.a-z0-9]+)",out,re.M)
        assert parsed
        return parsed
    result={}
    for f in ("paired_qk","paired_av","expf","__ieee754_expf"):
        x,y=code(a,f),code(b,f)
        assert len(x)==len(y)
        ops=sum(u[2]!=v[2] for u,v in zip(x,y))
        changed=[(j,u[1],v[1]) for j,(u,v) in enumerate(zip(x,y)) if u[1]!=v[1]]
        if f.startswith("paired_"):
            assert not ops and all(u[:4]==v[:4] and x[i][2]=="lwc1" for i,u,v in changed)
        result[f]=dict(kt=x[0][0],qx=y[0][0],words=len(x),opcode_changes=ops,relocations=len(changed))
        if f=="__ieee754_expf":
            for seq in (x,y):
                words={word for _,word,_ in seq}
                assert {"3c043eb1","24847219","3c043f85","24841592","3c033400"}<=words
    return result


def access_counts(bases,n,warm):
    """Even rows of the linked paired loops, cold or with a dirty latest KV.

    Walk the data lines of QK, three softmax score passes and paired AV.
    Omit stack, constants, history construction and instruction-cache state.
    This is a conflict sensitivity, not a trace of CPU cycles or PI traffic.
    """
    qbase,scores,dst,low,high=bases
    if n%2 or not 2<=n<=128:
        raise ValueError("paired rows only")
    tags=[-1]*512
    dirty=[False]*512
    count=Counter()
    def touch(addr,source,write=False):
        line=addr//16
        ix=line%512
        if tags[ix]!=line:
            count[source]+=1
            count["fill"]+=1
            if dirty[ix]:
                count["evict"]+=1
            tags[ix]=line
            dirty[ix]=False
        if write:
            dirty[ix]=True
    def row(pos,h):
        return (low if pos<64 else high)+h*16384+(pos%64)*256
    if warm:
        for side in (0,65536):
            for h in range(4):
                for i in range(0,256,16):
                    touch(row(n-1,h)+side+i,"seed",True)
        count.clear()
    for h in range(4):
        query=qbase+h*768
        out=dst+h*768
        for p in range(0,n,2):
            k=row(p,h)
            # Within an aligned 16B line the same five indices repeat.
            for i in range(0,256,4):
                touch(k+i,"K")
                touch(k+i+256,"K")
                for j in (0,256,512):
                    touch(query+i+j,"Q")
            for j in (0,512,1024):
                for idx in (p,p+1):
                    touch(scores+j+4*idx,"scores",True)
        for j in (0,512,1024):
            for write in (False,True,True):
                for i in range(0,n*4,16):
                    touch(scores+j+i,"scores",write)
        for i in range(0,768,16):
            touch(out+i,"AV",True)
        for p in range(0,n,2):
            for j in (0,512,1024):
                touch(scores+j+4*p,"scores")
            v=row(p,h)+65536
            for i in range(0,256,4):
                touch(v+i,"V")
                touch(v+i+256,"V")
                for j in (0,256,512):
                    touch(out+i+j,"AV")
                for j in (0,256,512):
                    touch(out+i+j,"AV",True)
    return dict(count)


def study():
    return {str(n): {k:{w:access_counts(b,n,w=="latest") for w in ("cold","latest")}
                     for k,b in LAYOUTS.items()} for n in (4,16,32,34,48,64,96,128)}


def run():
    root="/Volumes/NVM/T64-build"
    src=f"LAYOUTS={LAYOUTS!r}\n"
    compiled=subprocess.check_output(["fleet-ssh","-C",root,"mac.local","python3 -B -"],
        text=True,input="import json\n"+src+inspect.getsource(linked)+"\nprint(json.dumps(linked()))")
    cache=subprocess.check_output(["fleet-ssh","flux","python3 -B -"],text=True,
        input=src+"from collections import Counter\nimport json\n"+inspect.getsource(access_counts)
        +inspect.getsource(study)+"\nprint(json.dumps(study()))")
    return dict(addresses=LAYOUTS,code=json.loads(compiled),cache=json.loads(cache))


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
