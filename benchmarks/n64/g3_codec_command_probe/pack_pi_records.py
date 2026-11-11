"""Pack one trained shared/expert pair for the experimental PI probe.

The directory is probe-local, not the production loader ABI. No trained data is
written outside the private build directory and private probe ROMs.
"""
import hashlib
import json
from pathlib import Path
import struct
import sys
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


def trained_oracle(raw, rows, cols, fmt, groups):
    """Independent scalar GEMV oracle from the original uncompressed codes."""
    scales = align(rows*cols//2)
    out = []
    for row in range(128):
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
    a = pack_record(blob[shared:shared+shared_len], source.SHARED, fmt)
    b = pack_record(blob[expert:expert+expert_len], source.EXPERT, fmt)
    records = ((blob[shared:shared+shared_len], source.SHARED),
               (blob[expert:expert+expert_len], source.EXPERT))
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
    (out/'pi_payload.bin').write_bytes(a+b)
    def c_matrix(record):
        return ' {\n'+''.join('  {\n'+''.join('   {'+','.join(map(str,row))+'},\n' for row in matrix)+'  },\n' for matrix in record)+' },\n'
    (out/'trained_oracle.h').write_text('static const int32_t trained_expected[2][7][3][128] = {\n'+''.join(map(c_matrix,oracle))+'};\n')
    (out/'pi_manifest.h').write_text(f'#define PI_BYTES {len(a)}u\n#define PI_EXPERT {len(b)}u\n#define PI_EXPERT_OFFSET {len(a)}u\n#define PI_BUFFER_BYTES {max(len(a),len(b))}u\n')
    print(f'format={fmt} shared={len(a)} expert={len(b)}; directory/scale/code verification PASS')

if __name__ == '__main__': main()
