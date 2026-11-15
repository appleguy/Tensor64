"""Pack one trained shared/expert-0 pair per layer for the experimental PI probe.

The directory is probe-local, not the production loader ABI. No trained data is
written outside the private build directory and private probe ROMs.
"""
import hashlib
import json
from pathlib import Path
import struct
import sys
import zlib
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / 'g3_codec_probe'))
sys.path.insert(0, str(ROOT / 'docs/research_notes/2026-11-11_path_to_2toks'))
import codec
import scan_lossless as source


def align(n, a=64):
    return (n+a-1)//a*a


def pack_record(raw, shapes, fmt):
    spans = []
    pos = 0
    for _, rows, cols in shapes:
        length = rows*cols//2
        spans.append((pos, length))
        pos = align(pos+length)
        pos = align(pos+(rows//8)*((cols+63)//64)*2)
    assert pos <= len(raw)
    sections = []
    previous = 0
    for start, length in spans:
        sections.append((0, previous, raw[previous:start]))
        sections.append((1, start, raw[start:start+length]))
        previous = start+length
    sections.append((0, previous, raw[previous:]))
    header_bytes = align(16+20*len(sections))
    result = bytearray(header_bytes)
    struct.pack_into('>8sII', result, 0, b'T64REC01', len(raw), len(sections))
    for i, (kind, original, data) in enumerate(sections):
        stored = data
        if kind and fmt == 1:
            stored = codec.lossless_matrix_pack(data)
        elif kind and fmt == 2:
            stored = b''.join(codec.q3_pack(data[j:j+1024]) for j in range(0,len(data),1024))
        offset = len(result)
        struct.pack_into('>IIIII', result, 16+20*i, kind, original, len(data), offset, len(stored))
        result.extend(stored)
        result.extend(bytes(align(len(result))-len(result)))
    # Decode via directory offsets; validate every original non-code byte and
    # all code symbols, including matrix boundaries and Q3 integer rounding.
    rebuilt = bytearray(len(raw))
    for i in range(len(sections)):
        kind, original, length, offset, stored_len = struct.unpack_from('>IIIII', result, 16+20*i)
        assert offset >= header_bytes and offset+stored_len <= len(result)
        data = bytes(result[offset:offset+stored_len])
        if kind and fmt == 1:
            data = codec.lossless_matrix_decode(data, length//1024)
        elif kind and fmt == 2:
            data = codec.paired(codec.q3_decode(data, length*2)+8)
        assert len(data) == length
        if kind and fmt == 2:
            expected = (codec.symbols(raw[original:original+length]).astype(np.int16)//2)*2
            assert np.array_equal(codec.symbols(data), expected)
        else:
            assert data == raw[original:original+length]
        rebuilt[original:original+length] = data
    if fmt != 2:
        assert bytes(rebuilt) == raw
    return bytes(result)


def trained_oracle(raw, rows, cols, fmt, groups, output_rows=128):
    """Independent scalar GEMV oracle from the original uncompressed codes."""
    scales = align(rows*cols//2)
    out = []
    assert 0 < output_rows <= rows
    for row in range(output_rows):
        chunk, lane = divmod(row, 32)
        total = 0
        for group in range(groups):
            base = group*rows*32 + chunk*1024
            dot = 0
            for col in range(64):
                byte = raw[base+(lane//16)*512+col*8+(lane%8)]
                code = (byte & 15) if lane%16 < 8 else ((byte >> 4) ^ 8)
                if fmt == 2: code &= 14
                x = (col*173+41)%4093-2046
                dot += (code-8)*x
            scale = struct.unpack_from('>H',raw,scales+2*(group*(rows//8)+row//8))[0]
            assert scale <= 32767
            total += dot*scale//512
        assert -(1<<31) <= total < (1<<31)
        out.append(total)
    return out


def main():
    fmt = int(sys.argv[1]); out = Path(sys.argv[2]); assert fmt in (0,1,2)
    manifest = json.loads((source.BUILD/'manifest.json').read_text())
    rom = (source.BUILD/manifest['rom_file']).read_bytes()
    assert hashlib.sha256(rom).hexdigest() == manifest['rom_sha256'] == json.loads(source.COUNTER.read_text())['rom_sha256']
    asset = manifest['asset_layout']['x5v6_core_0.bin']
    blob = rom[asset['rom_offset']:asset['rom_offset']+asset['bytes']]
    assert blob[:8] == b'T64MOE01' and struct.unpack_from('>II',blob,8) == (2,10)
    shared, shared_len, expert, expert_len = struct.unpack_from('>IIII',blob,16)
    raw_schedule = []; routes = []
    for group in range(5):
        asset = manifest['asset_layout'][f'x5v6_core_{group}.bin']
        group_blob = rom[asset['rom_offset']:asset['rom_offset']+asset['bytes']]
        assert group_blob[:8] == b'T64MOE01' and struct.unpack_from('>II',group_blob,8)==(2,10)
        for local in range(2):
            so, sl, eo, el = struct.unpack_from('>IIII',group_blob,16+16*local)
            assert so+sl==eo and eo+10*el<=len(group_blob)
            # Production schedule: one routed expert per layer, the worst
            # lossless-encoded of the 10 (as Tick prices it); the route is
            # format independent so Q4/lossless outputs stay CRC-comparable.
            layer = 2*group+local
            experts = [group_blob[eo+e*el:eo+(e+1)*el] for e in range(10)]
            if layer == 0: route = 0  # trained_expected fixtures use layer-0 expert 0
            else: route = max(range(10), key=lambda e: (len(pack_record(experts[e], source.EXPERT, 1)), -e))
            routes.append(route)
            raw_schedule.extend((group_blob[so:so+sl],experts[route]))
    packed_schedule = [pack_record(raw, source.SHARED if i%2==0 else source.EXPERT, fmt)
                       for i,raw in enumerate(raw_schedule)]
    a,b = packed_schedule[:2]
    assert raw_schedule[0]==blob[shared:shared+shared_len] and raw_schedule[1]==blob[expert:expert+expert_len]
    records = ((raw_schedule[0], source.SHARED), (raw_schedule[1], source.EXPERT))
    oracle = []
    for raw, shapes in records:
        pos=0; matrices=[]
        for _, rows, cols in shapes:
            matrices.append([trained_oracle(raw[pos:], rows, cols, fmt, groups)
                             for groups in (1,2,cols//64)])
            pos=align(pos+rows*cols//2)
            pos=align(pos+(rows//8)*(cols//64)*2)
        while len(matrices)<7: matrices.append([[0]*128 for _ in range(3)])
        oracle.append(matrices)
    out.mkdir(parents=True, exist_ok=True)
    (out/'pi_payload.bin').write_bytes(b''.join(packed_schedule))
    def c_matrix(record):
        return ' {\n'+''.join('  {\n'+''.join('   {'+','.join(map(str,row))+'},\n' for row in matrix)+'  },\n' for matrix in record)+' },\n'
    ring_oracle = []
    for i, raw in enumerate(raw_schedule):
        values=[]; pos=0
        for _, rows, cols in source.SHARED if i%2==0 else source.EXPERT:
            values.extend(trained_oracle(raw[pos:],rows,cols,fmt,cols//64,rows))
            pos=align(pos+rows*cols//2)
            pos=align(pos+(rows//8)*(cols//64)*2)
        assert len(values)==(3200 if i%2==0 else 1792)
        ring_oracle.append(values+[0]*(3200-len(values)))
    (out/'trained_oracle.h').write_text('static const int32_t trained_expected[2][7][3][128] = {\n'+''.join(map(c_matrix,oracle))+'};\n'+
        'static const int32_t ring_expected[20][3200] = {\n'+
        ''.join(' {'+','.join(map(str,values))+'},\n' for values in ring_oracle)+'};\n')
    offsets=[]; pos=0
    for record in packed_schedule:
        offsets.append(pos); pos+=len(record)
    def c_array(name, values):
        return 'static const uint32_t '+name+'[20] = {'+','.join(str(v)+'u' for v in values)+'};\n'
    (out/'pi_manifest.h').write_text(f'#define PI_BYTES {len(a)}u\n#define PI_EXPERT {len(b)}u\n#define PI_EXPERT_OFFSET {len(a)}u\n#define PI_BUFFER_BYTES {max(map(len,packed_schedule))}u\n'+
        c_array('ring_offsets',offsets)+c_array('ring_bytes',map(len,packed_schedule))+
        c_array('ring_crc',(zlib.crc32(record) for record in packed_schedule))+
        '/* routed expert per layer: '+','.join(map(str,routes))+' */\n')
    print(f'format={fmt} records=20 bytes={pos} max_slot={max(map(len,packed_schedule))}; directory/scale/code verification PASS; routes={routes}')

if __name__ == '__main__': main()
