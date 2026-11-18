"""SC64-resident byte-BPE table format for the visitor tokenizer.

All integers are big endian. Sections are file-relative; hash slots are 16
bytes and are fetched in 512-byte blocks. Empty slots have a == 0xffffffff.
This module builds the asset only; it does not modify the running visitor.
"""
import struct

from benchmarks.n64.generate_tokenizer_asset import bytelevel_decoder

HEADER = struct.Struct('>8s7I')
RECORD = struct.Struct('>4I')
MAGIC = b'T64TOKC1'
EMPTY = 0xffffffff
BLOCK = 512


def pair_hash(a, b):
    """32-bit hash, deliberately simple to reproduce on the R4300i."""
    x = ((a * 0x9e3779b1) ^ (b * 0x85ebca6b)) & EMPTY
    x ^= x >> 16
    return x


def build(doc, *, falcon_utf8_fixture=False):
    """Build the existing layout; opt in only for the offline Falcon fixture.

    The fixture stores all literal added IDs, not HF skip-special metadata.
    It can represent missing *invalid UTF-8* byte IDs as EMPTY. Existing
    visitor encoders do not implement the Falcon input contract.
    """
    model = doc['model']
    if model['type'] != 'BPE' or doc['decoder']['type'] != 'ByteLevel':
        raise ValueError('expected byte-level BPE')
    vocab = model['vocab']
    count = len(vocab)
    if not count or count >= EMPTY or set(vocab.values()) != set(range(count)):
        raise ValueError('vocabulary IDs must be contiguous')
    decoder = bytelevel_decoder()
    added = doc.get('added_tokens', [])
    if any((not falcon_utf8_fixture and not x.get('special')) or x.get('single_word') or x.get('lstrip') or
           x.get('rstrip') or x.get('normalized') or not x['content'].isascii() or
           not x['content'] or '\0' in x['content'] or len(x['content']) > 512 or
           x['id'] != vocab.get(x['content']) for x in added):
        raise ValueError('unsupported added-token behavior')
    literals = {x['content'] for x in added}
    by_id = sorted(vocab, key=vocab.get)
    pool = bytearray()
    index = bytearray()
    for token in by_id:
        piece = token.encode() if token in literals else bytes(decoder[c] for c in token)
        index.extend(struct.pack('>II', len(pool), len(piece)))
        pool.extend(piece)
    inverse = {v: k for k, v in decoder.items()}
    byte_ids = bytearray()
    for i in range(256):
        char = inverse[i]
        if char in vocab:
            idx = vocab[char]
        elif falcon_utf8_fixture and (i in (0xc0, 0xc1) or i >= 0xf5):
            idx = EMPTY
        else:
            raise ValueError(f'missing ByteLevel alphabet byte 0x{i:02x}')
        byte_ids.extend(struct.pack('>I', idx))
    merges = model['merges']
    # At most 50% occupancy bounds expected probes. Empty tables still occupy
    # one whole PI block, so the reader never needs a short trailing block.
    slots = 32
    while slots < 2 * len(merges):
        slots *= 2
    table = bytearray(b'\xff' * (slots * RECORD.size))
    seen = set()
    for rank, merge in enumerate(merges):
        if isinstance(merge, str):
            merge = merge.split(' ')
        if len(merge) != 2:
            raise ValueError('invalid merge')
        a, b = merge
        key = (vocab[a], vocab[b])
        if key in seen:
            raise ValueError('duplicate merge')
        seen.add(key)
        slot = pair_hash(*key) & (slots - 1)
        while RECORD.unpack_from(table, slot * RECORD.size)[0] != EMPTY:
            slot = (slot + 1) & (slots - 1)
        RECORD.pack_into(table, slot * RECORD.size, *key, vocab[a + b], rank)
    byte_off = HEADER.size
    index_off = byte_off + len(byte_ids)
    pool_off = index_off + len(index)
    hash_off = (pool_off + len(pool) + BLOCK - 1) & -BLOCK
    result = bytearray(HEADER.pack(MAGIC, count, len(merges), slots,
                                   byte_off, index_off, pool_off, hash_off))
    result.extend(byte_ids)
    result.extend(index)
    result.extend(pool)
    result.extend(b'\0' * (hash_off - len(result)))
    result.extend(table)
    result.extend(struct.pack('>I', len(added)))
    for token in added:
        result.extend(struct.pack('>I', token['id']))
    return bytes(result)
