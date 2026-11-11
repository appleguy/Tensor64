"""Host prototype for bounded paired-Q4 transport; not an RSP implementation.

Within each 1024-byte Q4 tile the symbol order is low nibble then the
uncentered high nibble (high storage nibble XOR 8). Bit streams are MSB-first.
Lossless stream symbols 0..6 name a matrix codebook entry, 7 escapes with
four following literal bits. Raw tiles are stored verbatim when no smaller.
Q3 rounds each centered Q4 value down by two, clamps to [-4,3], and stores
q+4 in three bits; its integer oracle reconstructs 2*q with original scales.
"""
import numpy as np

TILE = 1024

def symbols(raw):
    x = np.frombuffer(raw, dtype=np.uint8)
    out = np.empty(x.size * 2, dtype=np.uint8)
    out[::2] = x & 15
    out[1::2] = (x >> 4) ^ 8
    return out

def paired(vals):
    v = np.asarray(vals, dtype=np.uint8)
    if len(v) % 2 or np.any(v > 15):
        raise ValueError('invalid paired symbols')
    return (v[::2] | ((v[1::2] ^ 8) << 4)).tobytes()

def bitpack(values, widths):
    bits = []
    for value, width in zip(values, widths):
        bits.extend((int(value) >> i) & 1 for i in range(width-1, -1, -1))
    return np.packbits(np.asarray(bits, dtype=np.uint8)).tobytes()

def codebook(raw):
    hist = np.bincount(symbols(raw), minlength=16)
    return bytes(sorted(range(16), key=lambda x: (-int(hist[x]), x))[:7])

def lossless_pack(tile, book):
    if len(tile) != TILE or len(book) != 7 or len(set(book)) != 7:
        raise ValueError('invalid tile or codebook')
    mapping = {x:i for i,x in enumerate(book)}
    vals, widths = [], []
    for symbol in symbols(tile):
        n = int(symbol)
        vals.append(mapping.get(n, 7)); widths.append(3)
        if n not in mapping:
            vals.append(n); widths.append(4)
    encoded = bitpack(vals, widths)
    if ((len(encoded) + 15) & ~15) >= TILE:
        return True, tile
    return False, encoded + bytes((-len(encoded)) % 16)

def lossless_decode(raw, book, is_raw):
    if is_raw:
        if len(raw) != TILE: raise ValueError('bad raw tile')
        return raw
    # Independent bit-at-a-time reader, not the packer's accumulator.
    offset = 0
    def read(n):
        nonlocal offset
        if offset + n > len(raw)*8: raise ValueError('truncated tile')
        value = 0
        for _ in range(n):
            value = (value << 1) | ((raw[offset // 8] >> (7-offset % 8)) & 1)
            offset += 1
        return value
    decoded = []
    for _ in range(TILE * 2):
        index = read(3)
        decoded.append(book[index] if index < 7 else read(4))
    return paired(decoded)

def q3_pack(tile):
    q = np.clip((symbols(tile).astype(np.int16) - 8) // 2, -4, 3) + 4
    return bitpack(q, [3] * len(q))

def q3_decode(raw, n_symbols):
    if len(raw)*8 < n_symbols*3: raise ValueError('truncated q3')
    bits = np.unpackbits(np.frombuffer(raw, np.uint8))[:n_symbols*3].reshape(-1,3)
    q = bits[:,0]*4 + bits[:,1]*2 + bits[:,2]
    return (q.astype(np.int16)-4)*2

def lossless_matrix_pack(raw):
    """Matrix ABI: 64-byte codebook, 64-aligned BE offset table, payload.

    Each tile entry gives its payload-relative byte offset and bit 31 marks
    raw storage; a final unflagged terminal offset bounds the last tile.
    The table and payload belong to this matrix only, preventing tile or
    matrix overreads. Scales remain in their original separate span.
    """
    import struct
    if not raw or len(raw) % TILE: raise ValueError('incomplete matrix tile')
    book = codebook(raw)
    payload = bytearray(); entries = []
    for i in range(0, len(raw), TILE):
        is_raw, tile = lossless_pack(raw[i:i+TILE], book)
        if len(payload) >= (1 << 31): raise ValueError('matrix too large')
        entries.append(len(payload) | (int(is_raw) << 31))
        payload.extend(tile)
    entries.append(len(payload))
    table = b''.join(struct.pack('>I', x) for x in entries)
    return book + bytes(57) + table + bytes((-len(table)) % 64) + payload

def lossless_matrix_decode(data, tiles):
    import struct
    if tiles <= 0: raise ValueError('invalid matrix size')
    table_end = 64 + ((4*(tiles+1)+63)//64)*64
    if len(data) < table_end: raise ValueError('truncated matrix header')
    book = data[:7]
    if len(set(book)) != 7 or any(x > 15 for x in book): raise ValueError('invalid codebook')
    entries = struct.unpack_from(f'>{tiles+1}I', data, 64)
    if entries[-1] & 0x80000000: raise ValueError('flagged terminal offset')
    offsets = [x & 0x7fffffff for x in entries]
    payload = data[table_end:]
    if offsets[0] != 0 or offsets[-1] != len(payload) or any(a > b for a,b in zip(offsets,offsets[1:])):
        raise ValueError('invalid tile boundaries')
    return b''.join(lossless_decode(payload[offsets[i]:offsets[i+1]],book,bool(entries[i]&0x80000000)) for i in range(tiles))

def lossless_record_pack(record, code_spans):
    """Preserve all non-code bytes, including scales, in ordered record parts.

    This host container is a list of (is_matrix, bytes) pairs, not a hardware
    record ABI. Code spans are byte offsets and lengths in the original record.
    """
    parts = []
    cursor = 0
    for start, length in code_spans:
        if start < cursor or length <= 0 or length % TILE or start + length > len(record):
            raise ValueError('invalid record code spans')
        parts.append((False, record[cursor:start]))
        parts.append((True, lossless_matrix_pack(record[start:start+length])))
        cursor = start + length
    parts.append((False, record[cursor:]))
    return parts

def lossless_record_decode(parts, code_lengths):
    if len(parts) != 2*len(code_lengths)+1: raise ValueError('invalid record parts')
    out = bytearray()
    for index, (is_matrix, data) in enumerate(parts):
        expected_matrix = bool(index % 2)
        if bool(is_matrix) != expected_matrix: raise ValueError('invalid record ordering')
        if expected_matrix:
            length = code_lengths[index//2]
            if length <= 0 or length % TILE: raise ValueError('invalid code length')
            out.extend(lossless_matrix_decode(data, length//TILE))
        else:
            out.extend(data)
    return bytes(out)
