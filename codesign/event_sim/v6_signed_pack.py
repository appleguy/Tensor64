"""Q6 signed metadata for the V6C packet and tied 104-row cartridge map.

Run python3 -B -m codesign.event_sim.v6_signed_pack --output PATH to
validate the pinned V8 Q6 weights in memory on Flux. No ROM or card I/O.
"""
from collections import Counter
from pathlib import Path
from struct import pack, unpack, unpack_from
import json
import subprocess
import sys

from . import v6_consumer_pack as packet


def units(bits):
    """Exact binary16 * 2**24, subject to the signed metadata contract."""
    if not 0 <= bits <= 65535 or bits == 0x8000:
        raise ValueError("invalid scale bits or negative zero")
    exponent, fraction = divmod(bits & 0x7fff, 1024)
    magnitude = ((1024 + fraction) << (exponent - 1)) if exponent else fraction
    value = -magnitude if bits & 0x8000 else magnitude
    if not -32768 <= value <= 32767:
        raise ValueError("scale not representable in signed Q6 metadata")
    return value


def encode_tile(blocks):
    """Preserve the 1664-byte SP DMA. Only the eight CPU halfwords change."""
    tile = packet.encode_tile("q6", blocks)
    scales = (units(bits) for bits in unpack_from(">8H", tile, 1664))
    return tile[:1664] + pack(">8h", *scales)


def unpack_lane(tile, lane):
    """Reconstruct one original Q6_K block, including the little-endian half."""
    block = packet.unpack_lane("q6", tile, lane)
    value = unpack_from("<h", block, 208)[0]
    half = pack("<e", value * 2.0**-24)
    if unpack("<e", half)[0] * 2**24 != value:
        raise ValueError("noncanonical signed scale")
    return block[:208] + half


def encode_band(native, rows, slabs):
    """Native row-major bytes to slab-major groups of eight Q6 rows."""
    if rows <= 0 or rows % 8 or slabs not in (2,3) or len(native) != rows*slabs*210:
        raise ValueError("expected full eight-row groups with two or three slabs")
    def block(r,s):
        a = (r*slabs+s)*210
        return native[a:a+210]
    return b"".join(encode_tile([block(r,s) for r in range(t,t+8)])
                    for s in range(slabs) for t in range(0,rows,8))


def embedding_native_row(token, tiles):
    """Accept the three complete packets addressed by v6_tied.gather."""
    if not 0 <= token < 32000 or len(tiles) != 3:
        raise ValueError("invalid tied row or number of tiles")
    return b"".join(unpack_lane(tile,token%8) for tile in tiles)


def _record(tile, native, lane, counters):
    scale = unpack_from(">h",tile,1664+2*lane)[0]
    bits = unpack_from("<H",native,208)[0]
    if unpack_from("<e",native,208)[0] * 2**24 != scale:
        raise ValueError("signed scale disagrees with independent IEEE decode")
    counters["blocks"] += 1
    counters["negative"] += scale < 0
    counters["subnormal"] += 0 < (bits & 0x7fff) < 1024
    counters["zero"] += scale == 0


def _tied(raw, tied, bounds):
    base,limit = bounds
    bands = tied.layout(base)
    end = bands[-1][0]+bands[-1][1]*630
    if end > limit or len(bands) != 308 or bands[-1][1] != 72:
        raise ValueError("unexpected tied table layout")
    cart = bytearray(end-base)
    token = 0
    for address,n in bands:
        band = encode_band(raw[630*token:630*(token+n)],n,3)
        cart[address-base:address-base+len(band)] = band
        token += n
    if token != 32000:
        raise ValueError("incomplete vocabulary")
    counters,examples = Counter(),{}
    owners = set()
    view = memoryview(cart)
    for token in range(32000):
        parts = tied.gather(base,token)
        start,n = bands[token//104]
        group = (token%104)//8
        expected = tuple((start+(slab*(n//8)+group)*1680,1680) for slab in range(3))
        if parts != expected:
            raise ValueError(("unexpected tied lane",token,parts))
        if any(size != 1680 or a < start or a+size > start+n*630
               or a//131072 != (a+size-1)//131072 for a,size in parts):
            raise ValueError(("bad tile read",token,parts))
        tiles = [view[a-base:a-base+size] for a,size in parts]
        owners.update((a,token%8) for a,_ in parts)
        native = raw[token*630:(token+1)*630]
        if embedding_native_row(token,tiles) != native:
            raise ValueError(("embedding mismatch",token))
        for slab,tile in enumerate(tiles):
            _record(tile,native[210*slab:210*(slab+1)],token%8,counters)
        if token in (0,7,8,103,104,207,208,31927,31928,31999):
            examples[token] = dict(lane=token%8,tiles=[a for a,_ in parts],
                                   units=[unpack_from(">h",t,1664+2*(token%8))[0] for t in tiles])
    if len(owners)!=96000:
        raise ValueError("duplicate or missing tied packet lanes")
    return dict(counters,rows=32000,bands=len(bands),tail_rows=bands[-1][1],
                start=base,end=end,payload=len(raw),padding=end-base-len(raw),
                tiles=32000*3//8,unique_tile_lanes=len(owners),samples=examples)


def _down(raw, geometry):
    """Reassemble each band using cold-scratch PI cuts, including interior tile seams."""
    counters = Counter()
    scratch,parts = geometry
    crossed = []
    samples = []
    for expert in range(24):
        for b,requests in enumerate(parts):
            pos = (expert*12+b)*26880
            band = raw[pos:pos+26880]
            encoded = encode_band(band,64,2)
            joined = bytearray()
            origin = (16*28416)+b*26880
            for address,size,dest,source in requests:
                if (source != origin+len(joined) or address != scratch+source or
                        dest != len(joined) or (address+size-1)//131072 != address//131072):
                    raise ValueError(("wrong Q6 PI cut",b,requests))
                joined.extend(encoded[address-scratch-origin:address-scratch-origin+size])
            if len(joined) != 26880:
                raise ValueError("incomplete down band")
            if len(requests)>1:
                counters["split_bands"] += 1
                if not expert:
                    first = requests[0][1]
                    crossed.append(dict(band=b,tile=first//1680,within_tile=first%1680,
                                        pieces=[(a,n) for a,n,_,_ in requests]))
            for index in range(16):
                tile = joined[index*1680:(index+1)*1680]
                slab,group = divmod(index,8)
                if (expert,b,index) in ((0,0,0),(23,11,15)):
                    samples.append(dict(expert=expert,band=b,tile=index,
                                        units=unpack_from(">8h",tile,1664)))
                for lane in range(8):
                    at = ((group*8+lane)*2+slab)*210
                    native = band[at:at+210]
                    if unpack_lane(tile,lane) != native:
                        raise ValueError(("down mismatch",expert,b,index,lane))
                    _record(tile,native,lane,counters)
    return dict(counters,experts=24,tiles=len(raw)//1680,split_examples=crossed,samples=samples)


def validate(source,expected,tied,bounds,geometry):
    sys.path.insert(0,str(Path.home()/"llama.cpp/gguf-py"))
    from gguf import GGUFReader
    if subprocess.check_output(["zhash",str(source)],text=True).split()[0] != expected:
        raise ValueError("wrong publisher Q4_K_M")
    reader = GGUFReader(str(source))
    names = {f"blk.{i}.ffn_down_exps.weight" for i in (0,3,6,9,10,11)}
    downs = {}
    head = None
    for tensor in reader.tensors:
        name = tensor.name
        if name not in names and name != "token_embd.weight":
            continue
        shape = (768,32000) if name=="token_embd.weight" else (512,768,24)
        if tensor.tensor_type.name!="Q6_K" or tuple(tensor.shape)!=shape:
            raise ValueError((name,tensor.tensor_type,tensor.shape))
        raw = memoryview(reader.data)[tensor.data_offset:tensor.data_offset+tensor.n_bytes]
        if name=="token_embd.weight":
            head = _tied(raw,tied,bounds)
        else:
            downs[name] = _down(raw,geometry)
    if not head or set(downs)!=names or head["blocks"]!=96000:
        raise ValueError("wrong Q6 selection")
    total = {k:sum(d[k] for d in downs.values())
             for k in ("blocks","tiles","negative","zero","subnormal","split_bands")}
    if total["blocks"]!=221184:
        raise ValueError("incomplete down packet stream")
    return dict(evidence="Flux CPU byte round-trip only",zhash=expected,
                blocks=head["blocks"]+total["blocks"],sp_bytes_per_tile=1664,
                metadata="8 big-endian signed int16 scales in units of 2^-24",
                head=head,downs=downs,down_total=total)


def run_flux():
    """Stream the owning codec and address functions as source, with no staging."""
    import inspect
    from benchmarks.n64.tinybrain.active_experts import MODEL
    from benchmarks.n64.tinybrain.weight_pair import Q4
    from . import v6_tied as tied
    from .v6_packed_experts import CART
    source = MODEL.with_name(MODEL.name.replace("Q8_0","Q4_K_M"))
    geometry = (packet.SCRATCH,packet.pi_bands(420,111,())[16:])
    def functions(*items):
        return "\n".join(inspect.getsource(f) for f in items)
    body = "\n".join((
        "import json, subprocess, sys\nfrom types import SimpleNamespace",
        "from pathlib import Path\nfrom collections import Counter\nfrom functools import lru_cache",
        "from struct import pack, unpack, unpack_from",
        f"NATIVE={packet.NATIVE!r}\nPACKET={packet.PACKET!r}",
        functions(packet._q6_native_index,packet.encode_tile,packet.unpack_lane),
        "packet=SimpleNamespace(encode_tile=encode_tile,unpack_lane=unpack_lane)",
        *(f"{k}={getattr(tied,k)!r}" for k in ("PAGE","WIDTH","ROWS","TILE","VOCAB")),
        functions(tied.pi_cuts,tied.layout,tied.gather),
        "tied=SimpleNamespace(layout=layout,gather=gather)",
        functions(units,encode_tile,unpack_lane,encode_band,embedding_native_row,
                  _record,_tied,_down,validate),
        f"print(json.dumps(validate(Path({str(source)!r}),{Q4!r},tied,{CART['head']!r},{geometry!r})))",
    ))
    cmd = ["fleet-ssh","flux","/mnt/d/t64/lmeval-20261226/venv/bin/python","-B","-"]
    return json.loads(subprocess.check_output(cmd,input=body,text=True))


if __name__ == "__main__":
    from argparse import ArgumentParser
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    result = run_flux()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print(result["blocks"],"verified",args.output)


# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.23.2
