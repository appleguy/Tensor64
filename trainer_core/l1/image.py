"""Convert host L1 export into panel-addressable cartridge data and raw Engram.
A payload, not a boot ROM. Host-only JSON is a build input for static guest offsets.
All offsets in the inventory are relative to the data file, not physical PI addresses.
"""
import hashlib
import json
import os
from pathlib import Path
import struct
import numpy as np

from .architecture import R1Architecture
from .export import Pack, tensor_directory
from .column_patch import ColumnPatch
from .rsp_layout import to_rsp, from_rsp

TILE = 1032
HEADER = 2048
EXPONENT_OFFSET = 128
HEADER_MAGIC = b'T64R1PI1'
HEADERS = {'r1-panel-v1': (HEADER_MAGIC, 1), 'r1-luv-v2': (b'T64R1PI2', 2),
           'r1-luv-v3': (b'T64R1PI3', 3)}
PATCH_START = 640
PATCH_SIZE = 1040
ENGRAM = 'engram.rows.weight'


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def panels(rows, cols, limit=72):
    if rows <= 0 or cols <= 0 or rows%32 or cols%64 or limit < cols//64:
        raise ValueError("unaligned or oversized R1 projection")
    groups = cols//64
    remain = rows//32
    while remain:
        tile_rows = min(remain, limit//groups)
        yield tile_rows
        remain -= tile_rows


def repanel(codes, scales, rows, cols, limit=72):
    """Each slice has all input groups for a disjoint set of 32-row blocks.
    Consume each panel as a local t64_mat with that many output rows.
    """
    groups = cols//64
    code = np.frombuffer(codes, np.uint8).reshape(groups,rows//32,1024)
    scale = np.frombuffer(scales, np.uint8).reshape(groups,rows//32,8)
    base = 0
    for n in panels(rows,cols,limit):
        blob = code[:,base:base+n].tobytes()+scale[:,base:base+n].tobytes()
        yield base*32, n*32, blob
        base += n


def _patch_bytes(patch, base, exponents):
    """Fit the Q6 fix in existing, DMA-aligned header slack."""
    if (len(base) != 32 or PATCH_START < EXPONENT_OFFSET + exponents or
            PATCH_START + PATCH_SIZE > HEADER):
        raise ValueError("down patch would overwrite image fields")
    blob = patch.encode()
    if len(blob) != PATCH_SIZE:
        raise ValueError("incorrect down patch size")
    checksum = hashlib.sha256(blob).digest()
    meta = dict(pack_sha256=base.hex(), sha256=checksum.hex(), offset=PATCH_START,
                size=len(blob), name=patch.name, expert=patch.expert,
                columns=list(patch.columns), shift=patch.shift)
    return base + checksum, blob, meta


def read_patch(index, header):
    """Validate both the index and protected binary payload before use."""
    end = EXPONENT_OFFSET + index["exponents"]
    if len(header) != HEADER or end > HEADER:
        raise ValueError("invalid image header")
    if index["schema"] != "r1-luv-v3":
        if "down_patch" in index or any(header[64:EXPONENT_OFFSET]) or any(header[end:]):
            raise ValueError("unrecognized data in reserved header")
        return None
    patch = ColumnPatch.decode(bytes(header[PATCH_START:PATCH_START+PATCH_SIZE]))
    hashes, blob, meta = _patch_bytes(patch, bytes(header[64:96]), index["exponents"])
    if (hashes != bytes(header[64:128]) or meta != index.get("down_patch") or
            any(header[end:PATCH_START]) or any(header[PATCH_START+len(blob):])):
        raise ValueError("bad patch binding")
    return patch


def write_image(pack, directory, limit=72, program_reserve=2**21, *, layout="r1-panel-v1",
                down_patch=None, pack_sha256=None):
    if layout not in HEADERS:
        raise ValueError("unsupported panel layout")
    magic, version = HEADERS[layout]
    if (version == 3) != (down_patch is not None) or (version == 3) != (pack_sha256 is not None):
        raise ValueError("v3 requires both down patch and exact base pack SHA")
    if version == 3 and hashlib.sha256(pack.raw).hexdigest() != pack_sha256:
        raise ValueError("patch base pack SHA mismatch")
    if limit not in (36,72,96) or program_reserve < 0 or program_reserve%16:
        raise ValueError("unsupported PI geometry or unaligned program reserve")
    R1Architecture(pack.config.get("refinement")).check_config(pack.config)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    cart = directory/'weights.bin'
    table = directory/'engram.fp16be'
    entries = {}
    exps = bytearray()
    expert = 0
    count = 0
    data_bytes = 0
    with cart.open('xb') as f:
        f.write(bytes(HEADER))
        for e in pack.header['tensors']:
            name,kind = e['name'],e['kind']
            if kind!='w4':
                continue
            raw = pack._bytes(e)
            planes = e['planes']
            rows,cols = e['shape']
            sz = rows*cols//2
            sc = rows*cols//256
            if len(raw)!=planes*(1+sz+sc):
                raise ValueError("bad W4 byte count")
            entries[name] = dict(e, exp=EXPONENT_OFFSET+len(exps), parts=[])
            exps.extend(raw[:planes])
            for j in range(planes):
                c = planes+j*sz
                s = planes+planes*sz+j*sc
                for begin,n,blob in repanel(raw[c:c+sz],raw[s:s+sc],rows,cols,limit):
                    if f.tell()%8 or len(blob)>limit*TILE or len(blob)%TILE:
                        raise ValueError("panel does not fit")
                    if version in (2, 3):
                        blob = to_rsp(blob, n, cols//64, raw[j])
                    entries[name]['parts'].append([j,begin,n,f.tell(),len(blob)])
                    f.write(blob)
                    data_bytes += len(blob)
                    count += 1
                    if planes==29:
                        expert += len(blob)
        if len(exps)>HEADER-EXPONENT_OFFSET or any(v not in (0,1) for v in exps):
            raise ValueError("unsupported exponent count or value")
        for e in pack.header['tensors']:
            if e['kind']=='w4' or e['name']==ENGRAM:
                continue
            if e['kind'] not in {'w8','f32be'}:
                raise ValueError("unknown scalar data")
            f.write(bytes((-f.tell())%16))
            entries[e['name']] = dict(e, physical=f.tell())
            f.write(pack._bytes(e))
        f.write(bytes((-f.tell())%16))
        size = f.tell()
        if size+program_reserve>2**26:
            raise ValueError("exceeds 64 MiB")
        e = pack.tensors[ENGRAM]
        with table.open('xb') as stream:
            stream.write(pack._bytes(e))
            stream.flush()
            os.fsync(stream.fileno())
        if table.stat().st_size!=2**29:
            raise ValueError("expected 512 MiB Engram")
        entries[ENGRAM] = dict(e)
        head = struct.pack('>8s6I',magic,version,limit,size,len(exps),count,program_reserve)
        f.seek(0)
        f.write(head+bytes.fromhex(digest(table)))
        if version == 3:
            hashes, blob, binding = _patch_bytes(down_patch, bytes.fromhex(pack_sha256), len(exps))
            f.write(hashes)
            f.seek(PATCH_START)
            f.write(blob)
        f.seek(EXPONENT_OFFSET)
        f.write(exps)
        f.flush()
        os.fsync(f.fileno())
    index = dict(schema=layout,header=pack.header,tensors=entries,limit=limit,
                 cartridge_payload=size,expert_bytes=expert,w4_bytes=data_bytes,
                 program_reserve=program_reserve,remaining=2**26-program_reserve-size,
                 panels=count,exponents=len(exps),engram_bytes=table.stat().st_size,
                 cart_sha256=digest(cart),engram_sha256=digest(table))
    if version == 3:
        index["down_patch"] = binding
    check_address_map(index, exps)
    with (directory/'index.json').open('x') as stream:
        json.dump(index,stream,sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    return index


def check_address_map(index, exponents):
    """Reconstruct every physical extent from the canonical, ordered tensor list.

    Hashes of the two binaries cannot detect a permuted JSON index. Never trust
    offsets, panel order or shapes copied from that second directory by itself.
    """
    limit = index['limit']
    if limit not in (36, 72, 96):
        raise ValueError("bad panel limit")
    entries = tensor_directory(index["header"]["tensors"])
    directory = index["tensors"]
    if set(entries) != set(directory) or ENGRAM not in entries:
        raise ValueError("image has a different tensor set")
    position = HEADER
    exp = bytearray()
    count = expert = 0
    for name, e in entries.items():
        if e["kind"] != "w4":
            continue
        rows, cols = e["shape"]
        expected = dict(e, exp=EXPONENT_OFFSET + len(exp), parts=[])
        exp.extend(e["exponents"])
        for j in range(e["planes"]):
            begin = 0
            for r in panels(rows, cols, limit):
                size = r * (cols // 64) * TILE
                expected["parts"].append([j, begin, 32*r, position, size])
                position += size
                count += 1
                if e["planes"] == 29:
                    expert += size
                begin += 32*r
        if directory[name] != expected:
            raise ValueError(f"bad physical panel map for {name}")
    if (len(exp) > HEADER-EXPONENT_OFFSET or bytes(exp) != bytes(exponents)
            or any(x > 1 for x in exp) or index["exponents"] != len(exp)
            or index["panels"] != count or index['expert_bytes'] != expert
            or index["w4_bytes"] != position-HEADER):
        raise ValueError("inconsistent panel totals or multipliers")
    for name, e in entries.items():
        if name == ENGRAM:
            if (e["kind"] != "f16be" or e["nbytes"] != 2**29
                    or directory[name] != e or index["engram_bytes"] != 2**29):
                raise ValueError("bad Engram image map")
        elif e["kind"] != "w4":
            position += -position % 16
            if e["kind"] not in ("w8", "f32be") or directory[name] != dict(e, physical=position):
                raise ValueError(f"bad scalar map for {name}")
            position += e["nbytes"]
    reserve = index["program_reserve"]
    position += -position % 16
    if (position != index["cartridge_payload"] or reserve < 0 or reserve % 16
            or position+reserve > 2**26 or index["remaining"] != 2**26-position-reserve):
        raise ValueError("inconsistent physical bounds")


class Image(Pack):
    """Re-read solely from the two images plus build index. No float state."""
    def __init__(self,directory):
        self.path = Path(directory)
        self.index = json.loads((self.path/'index.json').read_bytes())
        if self.index["schema"] not in HEADERS:
            raise ValueError("unsupported panel layout")
        magic, self.version = HEADERS[self.index["schema"]]
        self.header = self.index['header']
        self.config = self.header['config']
        R1Architecture(self.config.get('refinement')).check_config(self.config)
        self.tensors = self.index['tensors']
        table, cart = self.path/'engram.fp16be',self.path/'weights.bin'
        if (table.stat().st_size != 2**29 or cart.stat().st_size != self.index["cartridge_payload"]
                or cart.stat().st_size < HEADER):
            raise ValueError("wrong binary size")
        if digest(table)!=self.index['engram_sha256'] or digest(cart)!=self.index['cart_sha256']:
            raise ValueError("payload SHA mismatch")
        self.raw = np.memmap(cart,dtype=np.uint8,mode='r')
        self.sd = np.memmap(table,dtype='>f2',mode='r',shape=tuple(self.tensors[ENGRAM]['shape']))
        h = struct.unpack('>8s6I',self.raw[:32])
        expected = tuple(self.index[k] for k in ('limit','cartridge_payload','exponents','panels','program_reserve'))
        if h!=(magic,self.version,*expected) or bytes(self.raw[32:64]).hex()!=self.index['engram_sha256']:
            raise ValueError("bad image header")
        check_address_map(self.index, self.raw[EXPONENT_OFFSET:EXPONENT_OFFSET+self.index["exponents"]])
        self.down_patch = read_patch(self.index, self.raw[:HEADER])
        self.trace = self.header["trace"]

    def engram_rows(self):
        return self.sd

    def _bytes(self,e):
        if e['name']==ENGRAM:
            return memoryview(self.sd).cast('B')
        if e['kind']!='w4':
            off=e['physical']
            return memoryview(self.raw[off:off+e['nbytes']])
        rows,cols=e['shape']
        planes=e['planes']
        groups=cols//64
        exp=bytes(self.raw[e['exp']:e['exp']+planes])
        if list(exp)!=e['exponents']:
            raise ValueError("inconsistent W4 exponents")
        codes=np.empty((planes,groups,rows//32,1024),np.uint8)
        scales=np.empty((planes,groups,rows//32,8),np.uint8)
        cursor=np.zeros(planes,np.int64)
        for j,begin,n,offset,size in e['parts']:
            if not (0<=j<planes and cursor[j]==begin and n>0 and n%32==0
                    and begin+n<=rows and size==groups*(n//32)*TILE and offset%8==0):
                raise ValueError("invalid PI panel")
            block=self.raw[offset:offset+size]
            if self.version in (2, 3):
                block = np.frombuffer(from_rsp(block, n, groups, exp[j]), np.uint8)
            end=groups*(n//32)*1024
            section=slice(begin//32,(begin+n)//32)
            codes[j,:,section]=block[:end].reshape(groups,n//32,1024)
            scales[j,:,section]=block[end:].reshape(groups,n//32,8)
            cursor[j]+=n
        if (cursor!=rows).any():
            raise ValueError("incomplete plane")
        return memoryview(exp+codes.tobytes()+scales.tobytes())


def verify_image(pack, directory, *, down_patch=None):
    """Verify inverse layout for every tensor, including the complete SD payload."""
    restored = Image(directory)
    if down_patch is not None or restored.down_patch is not None:
        if (down_patch is None or restored.down_patch is None or
                down_patch.encode() != restored.down_patch.encode() or
                hashlib.sha256(pack.raw).hexdigest() != restored.index["down_patch"]["pack_sha256"]):
            raise ValueError("unexpected down patch or source pack")
    if restored.header != pack.header:
        raise ValueError("physical payload has a different program or tensor directory")
    for name, entry in pack.tensors.items():
        expected = hashlib.sha256(pack._bytes(entry)).digest()
        actual = hashlib.sha256(restored._bytes(restored.tensors[name])).digest()
        if expected != actual:
            raise ValueError(f"image round trip failed for {name}")
    return len(pack.tensors)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--layout", choices=tuple(HEADERS), default="r1-luv-v2")
    parser.add_argument("--limit", choices=(36,72,96), type=int, default=72)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--patch", type=Path)
    parser.add_argument("--pack-sha256")
    parser.add_argument("--patch-sha256")
    args = parser.parse_args()
    patch = None
    if args.patch or args.pack_sha256 or args.patch_sha256 or args.layout == "r1-luv-v3":
        if not (args.layout == "r1-luv-v3" and args.patch and args.pack_sha256 and args.patch_sha256):
            parser.error("v3 requires --patch, --pack-sha256 and --patch-sha256")
        raw = args.patch.read_bytes()
        if hashlib.sha256(raw).hexdigest() != args.patch_sha256 or digest(args.pack) != args.pack_sha256:
            parser.error("patch or base hash mismatch")
        patch = ColumnPatch.decode(raw)
    source = Pack(args.pack)
    if not args.verify_only:
        write_image(source, args.directory, args.limit, layout=args.layout,
                    down_patch=patch, pack_sha256=args.pack_sha256)
    checked = verify_image(source, args.directory, down_patch=patch)
    totals = json.loads((args.directory/"index.json").read_text())
    print(json.dumps(dict(checked=checked, source_sha256=digest(args.pack),
                          **{k:v for k,v in totals.items() if k not in ("header","tensors")})))
