#!/usr/bin/env python3
"""make_match.py --facts FACTS.txt --model BLINKDIR --out DIR [--wordings W.jsonl] [--threshold T] [--image NAME] [--native] [--emu EMU.bin --ask QUESTIONS.txt]
Writes words-<image>.bin, codes-<image>.bin, keys-<image>.bin for n1_match.h (layout there). FACTS.txt: one fact a line, blank lines
skipped, so fact k is line k of make_facts.py's output. BLINKDIR: minishlab/blink-8M (tokenizer.json, model.safetensors).
--wordings: {"n": 1-based fact, "questions": [...]} a line; the key is then the unit mean of fact and wordings. Big-endian unless --native.
--emu: append the three files to host_facts' EMU.bin for the emulator ROM, the word table cut to the words of QUESTIONS.txt (one a line)."""
import argparse, json, struct, sys
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
from tokenizers import Tokenizer

DIM = 256


def unit(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(n > 0, n, 1)


def int8(x):
    """Per-row int8 and its float32 scale, as vecmatch.py int8()."""
    s = np.abs(x).max(1, keepdims=True) / 127
    return np.round(x / np.where(s > 0, s, 1)).clip(-127, 127).astype(np.int8), s.astype(np.float32)


class Vectors:
    def __init__(self, folder):
        self.tok = Tokenizer.from_file(str(Path(folder) / 'tokenizer.json'))
        self.tok.no_padding()
        self.tok.no_truncation()
        tensors = load_file(str(Path(folder) / 'model.safetensors'))
        assert len(tensors) == 1
        self.rows, self.scales = int8(next(iter(tensors.values())).astype(np.float32))
        assert self.rows.shape[1] == DIM
        self.table = (self.rows.astype(np.float32) * self.scales).astype(np.float32)
        self.unk = self.tok.token_to_id('[UNK]')

    def embed(self, texts):
        """Unit sum of the int8 word rows, unknown words skipped."""
        out = np.zeros((len(texts), DIM), np.float32)
        for k, e in enumerate(self.tok.encode_batch(list(texts), add_special_tokens=False)):
            ids = [i for i in e.ids if i != self.unk]
            if ids:
                out[k] = np.add.reduce(self.table[ids], axis=0)
        return unit(out)


def read_facts(path):
    return [t.strip() for t in open(path) if t.strip()]


def keys_of(model, facts, wordings=None):
    if not wordings:
        return model.embed(facts)
    w = {r['n']: r['questions'] for r in map(json.loads, Path(wordings).read_text().splitlines())}
    return unit(np.stack([model.embed([f] + w.get(i + 1, [])).sum(0) for i, f in enumerate(facts)]))


def sectors(rows, scales, order):
    """One sector a row: 256 int8, float scale, zeros."""
    a = np.zeros(len(rows), np.dtype([('v', 'i1', DIM), ('s', order + 'f4'), ('pad', 'V252')]))
    a['v'], a['s'] = rows, scales[:, 0]
    return a.tobytes()


def emu(path, out, image, model, questions):
    """host_facts' EMU.bin: sector 0 = "FACT" and (first sector, sectors) a file; add files 3 to 5."""
    b = bytearray(Path(path).read_bytes())
    suffix = f'-{image}.bin' if image else '.bin'
    words, codes, keys = ((Path(out) / (n + suffix)).read_bytes() for n in ('words', 'codes', 'keys'))
    ids = sorted({i for t in questions for i in model.tok.encode(t, add_special_tokens=False).ids if i != model.unk})
    assert b[:4] == b'FACT' and len(ids) <= 255
    sparse = struct.pack('>256I', len(ids), *ids, *[0] * (255 - len(ids))) + b''.join(words[512 * i:512 * i + 512] for i in ids)
    for f, (data, logical) in enumerate(((sparse, len(words) // 512), (codes, len(codes) // 512), (keys, len(keys) // 512))):
        struct.pack_into('>2I', b, 4 + 8 * (3 + f), len(b) // 512, logical)
        b += data
    Path(path).write_bytes(bytes(b))
    print(f'emulator: {len(ids)} word rows, {len(b)} bytes')


def write(out, model, keys, threshold, image, native):
    order = '=' if native else '>'
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    img = image.encode('ascii')
    assert len(img) < 64 and len(keys) > 0
    head = b'N1MATCH1' + struct.pack(order + 'IIIf', len(keys), len(model.rows), DIM, threshold) + img.ljust(64, b'\0')
    bits = np.packbits(keys >= 0, axis=1)                    # 32 bytes, number 0 in the top bit of byte 0
    code = bits.view('>u8').astype(order + 'u8').tobytes()
    code += bytes(-len(code) % 512)
    suffix = f'-{image}.bin' if image else '.bin'
    (out / ('words' + suffix)).write_bytes(sectors(model.rows, model.scales, order))
    (out / ('codes' + suffix)).write_bytes(head.ljust(512, b'\0') + code)
    (out / ('keys' + suffix)).write_bytes(sectors(*int8(keys), order))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--facts', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--wordings')
    # default: blink int8, statement keys, 46 facts, 5% of unrelated questions still get a fact (engram vec-results.json); not tuned
    ap.add_argument('--threshold', type=float, default=0.394)
    ap.add_argument('--image', default='')
    ap.add_argument('--native', action='store_true')
    ap.add_argument('--emu')
    ap.add_argument('--ask')
    a = ap.parse_args()
    facts = read_facts(a.facts)
    if not facts:
        sys.exit('make_match: no facts')
    model = Vectors(a.model)
    write(a.out, model, keys_of(model, facts, a.wordings), a.threshold, a.image, a.native)
    print(f'{len(facts)} facts, {len(model.rows)} words, threshold {a.threshold} -> {a.out}')
    if a.emu:
        emu(a.emu, a.out, a.image, model, read_facts(a.ask))
