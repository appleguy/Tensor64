"""Strict PI-only scorer. The transfer log and readback are orthogonal evidence."""
from hashlib import sha256
import json
from pathlib import Path
from zlib import crc32


def require(cond, why):
    if not cond:
        raise ValueError(why)


def digest(x):
    return sha256(x).hexdigest()


def _read_screen(path, *, story=False):
    """Decode only the deployer's small status or full story RGBA capture."""
    import struct
    import zlib
    data = path.read_bytes()
    require(data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) < 131072, "PNG signature")
    off, raw, hdr = 8, bytearray(), None
    while off < len(data):
        n, tag = struct.unpack_from(">I4s", data, off)
        require(off + 12 + n <= len(data), "PNG truncated")
        part = data[off+8:off+8+n]
        require(crc32(tag + part) == struct.unpack_from(">I", data, off+8+n)[0], "PNG checksum")
        if tag == b"IHDR":
            hdr = struct.unpack(">IIBBBBB", part)
        if tag == b"IDAT":
            raw.extend(part)
        off += n+12
    w,h = (320,240) if story else (160,32)
    stride = w*4
    require(hdr == (w,h,8,6,0,0,0) and tag == b"IEND", "unexpected RGBA capture shape")
    dec = zlib.decompressobj()
    raster = dec.decompress(raw, h*(stride+1)+1)
    require(dec.eof and len(raster) == h*(stride+1), "raster size")
    output = bytearray()
    prev = bytearray(stride)
    for start in range(0, len(raster), stride+1):
        filt = raster[start]
        require(filt < 5, "PNG filter")
        row = bytearray(raster[start+1:start+1+stride])
        for i in range(stride):
            a = row[i-4] if i >= 4 else 0
            b = prev[i]
            c = prev[i-4] if i >= 4 else 0
            p = a+b-c
            paeth = min((a,b,c), key=lambda v:abs(p-v))
            row[i] = (row[i] + (0,a,b,(a+b)//2,paeth)[filt]) & 255
        for i in range(0,stride,4):
            r,g,b,a = row[i:i+4]
            require((r|g|b)&7 == 0 and a in (0,255), "expected RGB5551 screenshot")
            word = (r<<8) | (g<<3) | (b>>2) | (a>>7)
            output.extend(word.to_bytes(2,"big"))
        prev = row
    return output


def reconstruct_mailbox(folder):
    """Replay the framebuffer and *each* logged overwrite at the same base."""
    png, = folder.glob("screenshot-*.png")
    packet = _read_screen(png)
    lines = (folder/"panel-guest-20261212.log").read_bytes().splitlines()
    writes = [line+b"\n" for line in lines if line.startswith((b"T64STATUS,SCREEN,",b"LBOOT,"))]
    require(len(writes)==12 and writes[0].startswith(b"T64STATUS,SCREEN,phase=BOOT,width=160,height=32,")
            and writes[-1]==b"LBOOT,DONE,1,1,8\n", "missing USB write")
    for write in writes:
        require(0 < len(write) <= 512, "unrecognized debug packet")
        packet[:len(write)] = write
    return packet


def media_check(rom, manifest, readback=None):
    """Check all ROM bytes, including reconstructed N64 USB and UI writes."""
    body = Path(rom).read_bytes()
    raw = Path(manifest).read_bytes()
    d = json.loads(raw)
    require(d["schema"] == "t64.lboot.1" and digest(raw).encode() in body[:0x140000], "manifest")
    m = d["image"]
    require(m["base"] == 0x10000000 and len(body) == m["size"] == 66945024 and
            m["segments"] == [[0x140000,58708480],[0x3900000,66940360]] and
            m["save"] == [0x3fe0000,0x4000000] and m["logger"] == [0x3800000,0x3900000], "map")
    payload = b"".join(body[lo:hi] for lo,hi in m["segments"])
    require(digest(payload) == d["capsule"] and digest(payload[640:1680]) == d["patch"], "payload")
    require(not any(body[58708480:0x3900000]+body[66940360:]), "expected zero gap and pad")
    require(len(d["commands"]) == 1584 and len(d["phases"]) == 5, "coverage")
    ram = bytearray(b"\xa5") * 0x73e1c0
    cursor = 0
    cover = []
    for i,p in enumerate(d["phases"]):
        require(p["first"] == cursor and p["count"] == (33,894,219,219,219)[i], "phase bounds")
        total = 0
        for k in range(p["count"]):
            s,t,n,c = d["commands"][cursor]
            src = s-m["base"]
            require(n > 0 and not ((src|n)&7 or t&15) and any(a<=src<src+n<=b for a,b in m["segments"]), "PI extent")
            require(0xb0000 <= t < t+n <= len(ram), "RDRAM extent")
            if i:
                require(t == [2293760,4343808][k%2] and n <= 99072, "stream bank")
            if i < 2:
                cover.append((src,src+n))
            part = body[src:src+n]
            require(crc32(part) == c, "descriptor CRC")
            ram[t:t+n] = part
            cursor += 1
            total += n
        require(total == p["size"] == (5258184,59311104,13737984,13737984,13737984)[i], "byte count")
        require(crc32(ram[0xb0000:]) == p["ram_crc"], "reference CRC")
    ranges = []
    for begin,end in sorted(cover):
        if ranges and begin == ranges[-1][1]:
            ranges[-1][1] = end
        else:
            ranges.append([begin,end])
    require(ranges == m["segments"], "missing, overlapping or misplaced byte")
    if readback is None:
        return d
    after = Path(readback).read_bytes()
    start = m["logger"][0]
    packet = reconstruct_mailbox(Path(readback).parent)
    end = start+len(packet)
    require(len(packet)==10240 and len(after)==len(body), "unexpected ROM or screen size")
    require(after[:start]==body[:start] and after[end:]==body[end:], "ROM changed outside the screen")
    require(after[start:end]==packet, "screen or USB logs differ from readback")
    return dict(sha256=digest(after), model=digest(payload), mailbox_offset=start, mailbox_bytes=len(packet),
                differing=sum(bool(v) for v in packet), end=next((i+1 for i in range(len(packet)-1,-1,-1) if packet[i]),0),
                packet_sha256=digest(packet), reconstructed=True, unexplained=0)


def check(log, rom, manifest, console_session=None):
    d = media_check(rom, manifest)
    raw = Path(log).read_bytes()
    lines = raw.decode(errors="replace").splitlines()
    identity = digest(Path(rom).read_bytes())
    require(lines.count("ROM_SHA256="+identity) == 1, "ROM binding")
    if console_session is not None:
        require(lines.count("T64RUNNER,SESSION,id="+console_session) == 1, "session binding")
    require(not any(l.startswith(("ERROR,","T64BENCH,CRASH")) for l in lines), "guest error")
    events = [l.split(",")[1:] for l in lines if l.startswith("LBOOT,")]
    require(len(events)==11 and events[-1]==["DONE","1","1","8"], "incomplete run")
    pin = digest(Path(manifest).read_bytes())
    head, alloc = events[:2]
    require(len(head)==7 and head[:5]==["START","1","E3fix-ceea59df",pin,d["capsule"]],"pin")
    incoming, idle = (int(x,16) for x in head[5:])
    require((incoming&7) in (0,4) and not idle&7, "PI handoff")
    require(alloc[0]=="ARENA" and alloc[-1]=="1", "allocation")
    size, begin, length, low, high = (int(x,16) for x in alloc[1:-1])
    require(size==8388608 and [low,high]==d["ram"]==[0xb0000,0x73e1c0] and
            begin<=low<high<=begin+length<=size, "allocation bounds")
    result = []
    for ev,(j,burst) in zip(events[2:-1],[(0,0),(1,0),(2,0),(2,1),(3,0),(3,1),(4,0),(4,1)]):
        p = d["phases"][j]
        require(len(ev)==15 and ev[0]=="PHASE" and ev[-1]=="1", "phase")
        idx,b,n,size,total,peak,wall = map(int,ev[1:8])
        crc,before,fast,end,after,err = (int(x,16) for x in ev[8:-1])
        require((idx,b,n,size,crc)==(j,burst,p["count"],p["size"],p["ram_crc"]),"transfer counts and CRC")
        require(before==after and fast==end==0x000f0305 and not err, "Domain 1")
        require(0<peak<total<=wall, "timestamp interval")
        row = dict(phase=p["phase"], burst=bool(b), commands=n, size=size, crc=crc, restored=after)
        if console_session is not None:
            row.update(sum_ticks=total, max_ticks=peak, wall_ticks=wall,
                       service_ms=total/46875, service_MB_s=size*46.875/total)
            if burst:
                row.update(wall_ms=wall/46875, wall_MB_s=size*46.875/wall)
        result.append(row)
    return dict(evidence="PHYS" if console_session else "EMU", scope="PI only, warm reset",
                rom=identity, manifest=pin, capsule=d["capsule"], log=digest(raw), arena=alloc[1:-1],
                incoming=incoming, idle=idle, checked=1584, rows=result)


if __name__ == "__main__":
    import argparse
    p=argparse.ArgumentParser()
    for name in ("log","rom","manifest"):
        p.add_argument(name, type=Path)
    a=p.parse_args()
    print(json.dumps(check(a.log,a.rom,a.manifest),indent=2))
