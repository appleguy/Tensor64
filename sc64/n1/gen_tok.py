#!/usr/bin/env python3
"""gen_tok.py [--bpe tokenizer.json] [--wp tokenizer.json] [--out DIR]    (standard library only; run with python3 -I)
Builds the two cartridge tables n1_bpe.bin and n1_wp.bin from the tokenizer files. All numbers are big-endian.
Stops if a tokenizer's settings are not the ones n1_bpe.h / n1_wp.h implement."""
import argparse, hashlib, json, struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
BPE = HERE / 'pebble-2k-tokenizer.json'          # not in the tree: give --bpe
WP = HERE / 'ref/blink-8M/tokenizer.json'


def need(ok, what):
    if not ok:
        raise SystemExit('gen_tok: ' + what)


def byte_chars():
    """GPT-2's byte -> printable character map."""
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    out, extra = {b: chr(b) for b in keep}, 0
    for b in range(256):
        if b not in out:
            out[b] = chr(256 + extra)
            extra += 1
    return out


def bpe_table(path):
    t = json.loads(path.read_text())
    m, pre = t['model'], t['pre_tokenizer']
    need(m['type'] == 'BPE' and not m['byte_fallback'] and not m['ignore_merges'] and m['unk_token'] is None
         and m['continuing_subword_prefix'] is None and m['end_of_word_suffix'] is None, 'BPE model settings differ')
    need(pre['type'] == 'ByteLevel' and not pre['add_prefix_space'] and pre['use_regex'] and t['normalizer'] is None,
         'BPE pre-tokenizer differs')
    need([(a['id'], a['content']) for a in t['added_tokens']] == [(0, '<|eos|>')], 'BPE added tokens differ')
    vocab = m['vocab']
    merges = [x.split(' ') if isinstance(x, str) else x for x in m['merges']]
    first = vocab[merges[0][0] + merges[0][1]]
    need(all(vocab[a + b] == first + i for i, (a, b) in enumerate(merges)), 'merged ids are not in rank order')
    chars = byte_chars()
    body = b''.join(struct.pack('>H', vocab[chars[b]]) for b in range(128))
    body += b''.join(struct.pack('>HH', vocab[a], vocab[b]) for a, b in merges)
    size = (16 + len(body) + 15) // 16 * 16
    blob = b'N1BP' + struct.pack('>HHII', len(merges), first, size, 0) + body
    need(size <= 8192 and len(merges) < 4096, 'BPE table over N1_BPE_TABMAX')
    return blob.ljust(size, b'\0'), dict(merges=len(merges), vocab=len(vocab))


def lcp(a, b):
    n = 0
    while n < len(a) and n < len(b) and a[n] == b[n]:
        n += 1
    return n


def entry(key, ident, shared):
    new = len(key) - shared
    head = bytes([shared << 4 | new]) if shared < 15 and new < 16 else bytes([0xF0, shared, new])
    return head + key[shared:] + struct.pack('>H', ident)


def blocks(items):
    """items: sorted [(key bytes, id)]. -> (separators, 512-byte blocks). A block opens with a copy of the last entry of
    the block before, so the last entry at or before any string >= the separator is inside the block."""
    have = dict(items)
    seps, out, i = [], [], 0
    while i < len(items):
        key, ident = items[i - 1] if i else items[0]
        starts = [n for n in range(1, len(key)) if key[:n] in have]
        head = struct.pack('>I', sum(1 << (n - 1) for n in starts)) + b''.join(struct.pack('>H', have[key[:n]]) for n in starts)
        body, count, last = entry(key, ident, 0), 1, key
        j = i or 1
        while j < len(items) and count < 255:
            e = entry(items[j][0], items[j][1], lcp(last, items[j][0]))
            if 2 + len(head) + len(body) + len(e) > 512:
                break
            body, count, last, j = body + e, count + 1, items[j][0], j + 1
        seps.append(items[i][0][:lcp(items[i - 1][0], items[i][0]) + 1] if i else b'')
        out.append((bytes([count, len(starts)]) + head + body).ljust(512, b'\0'))
        i = j
    return seps, out


def wp_table(path):
    t = json.loads(path.read_text())
    m, norm = t['model'], t['normalizer']
    need(m['type'] == 'WordPiece' and m['continuing_subword_prefix'] == '##' and m['unk_token'] == '[UNK]'
         and m['max_input_chars_per_word'] == 100, 'WordPiece model settings differ')
    need(norm['type'] == 'BertNormalizer' and norm['lowercase'] and norm['clean_text'] and norm['strip_accents'] is None
         and t['pre_tokenizer']['type'] == 'BertPreTokenizer', 'WordPiece normalizer or pre-tokenizer differs')
    need([(a['id'], a['content'], a['normalized']) for a in t['added_tokens']] == [(0, '[UNK]', False)],
         'WordPiece added tokens differ')
    vocab = m['vocab']
    need(vocab['[UNK]'] == 0 and len(vocab) <= 65535, 'WordPiece ids differ')
    dicts = [[], []]
    for word, ident in vocab.items():
        cont = word.startswith('##') and len(word) > 2
        key = word[2:] if cont else word
        # ASCII lower-case entries only: nothing else can come out of ASCII input ("[UNK]" is handled in C)
        if ident and key.isascii() and key == key.lower() and not (word.startswith('##') and not cont):
            need(len(key) <= 20, 'entry longer than 20: ' + word)
            dicts[cont].append((key.encode(), ident))
    direct, parts = b'', []
    for d in dicts:
        d.sort()
        one = {k[0]: i for k, i in d if len(k) == 1}
        direct += b''.join(struct.pack('>H', one.get(c, 0)) for c in range(128))
        parts.append(blocks(d))
    seps = [b''.join(bytes([len(s)]) + s for s in p[0]) for p in parts]
    csep = 16 + len(direct) + len(seps[0])
    front_len = (csep + len(seps[1]) + 511) // 512 * 512
    need(front_len <= 4096, 'front part over N1_WP_FRONTMAX')
    nb = [len(p[1]) for p in parts]
    size = front_len + 512 * sum(nb)
    head = b'N1WP' + struct.pack('>HHHHI', nb[0], nb[1], front_len, csep, size)
    blob = (head + direct + seps[0] + seps[1]).ljust(front_len, b'\0') + b''.join(parts[0][1] + parts[1][1])
    return blob, dict(words=len(dicts[0]), pieces=len(dicts[1]), vocab=len(vocab), front=front_len,
                      word_blocks=nb[0], piece_blocks=nb[1])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--bpe', type=Path, default=BPE)
    ap.add_argument('--wp', type=Path, default=WP)
    ap.add_argument('--out', type=Path, default=HERE / 'build')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for name, make, src in (('n1_bpe.bin', bpe_table, a.bpe), ('n1_wp.bin', wp_table, a.wp)):
        if name == 'n1_wp.bin' and not src.exists():     # the fact matcher's table: only if its tokenizer is there
            continue
        blob, info = make(src)
        (a.out / name).write_bytes(blob)
        print(f'{name}: {len(blob)} bytes, {info}, sha256 {hashlib.sha256(blob).hexdigest()[:16]}, '
              f'from {src.name} {hashlib.sha256(src.read_bytes()).hexdigest()[:16]}')
