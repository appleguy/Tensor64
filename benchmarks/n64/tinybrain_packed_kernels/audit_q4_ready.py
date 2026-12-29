"""Link and COP1 audit. Pipe to python on the build host in the SDK output root."""
from collections import Counter
from pathlib import Path
import json
import struct
import subprocess


def require(condition, label):
    if not condition:
        raise ValueError(label)


def digest(path):
    return subprocess.check_output(["zhash", str(path)], text=True).split()[0]


def audit():
    root = "tinybrain_packed_kernels"
    rom = Path(root+".z64")
    elf = Path("obj", root+".elf")
    raw, image = elf.read_bytes(), rom.read_bytes()
    require(raw[:6] == b"\x7fELF\x01\x02", "N64 ELF")
    ph = struct.unpack_from(">I", raw, 28)[0]
    step, count = struct.unpack_from(">HH", raw, 42)
    segments = [struct.unpack_from(">8I", raw, ph+step*i) for i in range(count)]

    def read(address, n):
        for typ, off, start, _, size, *_ in segments:
            if typ == 1 and start <= address and address+n <= start+size:
                begin = off+address-start
                return raw[begin:begin+n]
        raise ValueError(hex(address))

    sym = {}
    for line in Path("cpu.nm").read_text().splitlines():
        p = line.split()
        if len(p) in (3,4):
            sym.setdefault(p[-1],[]).append((int(p[0],16),int(p[1],16) if len(p)==4 else 0))
    report = dict(rom=digest(rom), elf=digest(elf), images={}, functions={}, arrays={})
    blobs = []
    for tag, expected in (("q4s",832),("q4d",1344),("q4r",1824)):
        start, end = [sym["tb_pk_"+tag+"_"+s][0][0] for s in ("start","end")]
        blob = read(start,end-start)
        file = Path("obj",("q4_strip" if tag=="q4s" else tag)+".bin")
        require(start%16==0 and len(blob)==expected<=2048 and blob==file.read_bytes()
                and image.count(blob)==1,tag)
        require(blob[0x104:0x108]==bytes.fromhex("0000000d"),"terminal BREAK")
        report["images"][tag]=dict(start=hex(start),bytes=len(blob),zhash=digest(file))
        blobs.append(blob)
    # Exactly the same driver on stock and dot. The ready format changes
    # DMA sizes and bank locations but not the scheduled dot instructions.
    require(blobs[0][:320]==blobs[1][:320],"stock strip driver")
    require(blobs[1][320:0x514]==blobs[2][320:0x514],"different affine dot")
    ready=list(w[0] for w in struct.iter_unpack(">I",blobs[2]))
    ssv=[(w&127)*2 for w in ready if w>>26==58 and (w>>11)&31==1]
    require(sorted(ssv)==list(range(0,128,2)),"SSV store coverage")

    live=[]
    for name, size in (("qr",3104),("q4s_raw",1568),("result",544),
                       ("packed",80640),("prepared",1680),("qr_config",32)):
        rows=sym[name]
        require(len(rows)==(2 if name in ("qr","q4s_raw","qr_config") else 1),name)
        for addr,n in rows:
            require(addr%16==0 and n==size,name)
            live.append((addr,addr+n))
        report["arrays"][name]=[(hex(addr),n) for addr,n in rows]
    live.sort()
    require(all(a[1]<=b[0] for a,b in zip(live,live[1:])),"overlap")

    for name in ("main","wait_sp","reduce","q4s_fold","tb_pk_project_q4_ready",
                 "tb_pk_project_q4_dot","tb_pk_project_q4_strip","lean_project_q4_ready",
                 "lean_project_q4_dot","lean_project_q4_strip","lean_drain"):
        report["functions"][name]=[]
        for start,n in sym[name]:
            words=[w[0] for w in struct.iter_unpack(">I",read(start,n))]
            shape=Counter()
            for i,w in enumerate(words):
                if (w&0xffe0ffff)==0x40004800:
                    require(words[i+1:i+5]==[0]*4,"Count gap "+hex(start+4*i))
                    shape["Count"]+=1
                if w>>26==17 and (w>>21)&31 in (16,20):
                    fmt=(w>>21)&31
                    shape[{(16,0):"add.s",(16,1):"sub.s",(16,2):"mul.s",
                           (20,32):"cvt.s.w"}.get((fmt,w&63),"other")]+=1
                if w>>26==0x31:
                    shape["lwc1"]+=1
            if name=="lean_project_q4_ready":
                require([shape[k] for k in ("cvt.s.w","mul.s","sub.s","add.s","lwc1")]
                        ==[16,24,8,8,41],"FP operations")
            if name.startswith("lean_project") or name in ("main","wait_sp"):
                require(shape["Count"]>0,name)
            report["functions"][name].append(dict(start=hex(start),bytes=n,ops=shape))
    return report


if __name__ == "__main__":
    print(json.dumps(audit(),indent=2))
