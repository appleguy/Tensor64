"""Generate bounded, unmodified local witnesses for all physically populated pages."""
import hashlib
import json
import struct
from pathlib import Path

PAGE=1<<17

def rows(capsule, manifest):
    if hashlib.sha256(capsule).hexdigest()!=manifest['capsule']:
        raise ValueError("wrong model")
    off=0
    pages=[]
    for lo,hi in manifest['image']['segments']:
        if lo%PAGE or lo>=hi or hi>0x3fe0000 or (lo<0x3900000 and hi>0x3800000):
            raise ValueError("page range")
        for a in range(lo,hi,PAGE):
            if a+4096+32>hi:
                raise ValueError("short page")
            i=off+a-lo
            # Never use the previous bytes of a segment start. Every other
            # page has 16 bytes before it that can legally be fetched.
            data=[]
            for delta in (0,4096):
                prefix=bytes(16) if a==lo and not delta else capsule[i+delta-16:i+delta]
                data.extend(struct.unpack('>12I',prefix+capsule[i+delta:i+delta+32]))
            pages.append((a>>17,int(a==lo),*data))
        off+=hi-lo
    if off!=len(capsule) or len(pages)!=493 or len({r[0] for r in pages})!=493:
        raise ValueError("incomplete pages")
    return pages

if __name__=='__main__':
    print("static const uint32_t sweep_words[493][26]={")
    for r in rows(Path('capsule.bin').read_bytes(),json.loads(Path('manifest.json').read_bytes())):
        print("{"+",".join(f"0x{v:08x}u" for v in r)+"},")
    print("};")
