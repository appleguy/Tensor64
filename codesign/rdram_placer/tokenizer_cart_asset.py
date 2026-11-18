"""Deterministic SC64 tokenizer cart asset (T64TOKC1) for the LFM3 2K/4K/8K students.

Builds the asset with the existing visitor_cart_layout.build (same input, same
sha256), derives a visitor-v2 ledger carrying the cart asset, runs check_ledger
on it, round-trips heldout lines through the real C reader, and prints the
byte-cost table. Heldout text is read from a private dir and never written out.

  PYTHONPATH=<repo> python -B codesign/rdram_placer/tokenizer_cart_asset.py \
      --out DIR [--heldout-dir DIR] [--lines 1000]
"""
import argparse
import ctypes as c
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'benchmarks/n64/g3_champ16k_runtime_v1'))

from check_ledger import check_ledger  # noqa: E402
from benchmarks.n64.g3_champ16k_runtime_v1.visitor_cart_layout import build  # noqa: E402
from benchmarks.n64.g3_champ16k_runtime_v1.test_visitor_cart_reader import Cart, READ  # noqa: E402

TOK_ROOT = Path('/Volumes/NVM/Tensor64-Private/working/tok-match/best/LFM3-1.7B')
SIZES = (2048, 4096, 8192)
BASE_LEDGER = HERE / 'visitor_layout_v2' / 'solved_ledger_v2.json'
SCRATCH = '/Volumes/NVM/AI_Agent_Runtime/tmp'
D_MODEL, HEAD_RANK = 640, 128
CART_STRUCT_BYTES = 564  # 32-bit N64 Cart: read+opaque 8, 11 u32 fields 44, block 512


def sha(b):
    return hashlib.sha256(b).hexdigest()


def build_asset(tok_path):
    """Build twice and require identical bytes (determinism)."""
    doc = json.loads(Path(tok_path).read_text())
    a, b = build(doc), build(doc)
    if a != b:
        raise SystemExit(f'non-deterministic build: {tok_path}')
    return doc, a


def derived_ledger(tok_sha, blob, rom_offset):
    """Check a proposed asset against a *fixture slot*, not a candidate link."""
    ledger = json.loads(BASE_LEDGER.read_text())
    slot = ledger['tokenizer_cart_asset']
    if (type(rom_offset) is not int or rom_offset % 16 or not blob
            or rom_offset < slot['rom_offset']
            or rom_offset + len(blob) > slot['rom_offset'] + slot['bytes']):
        raise ValueError('tokenizer must fit the 16-byte-aligned visitor cart fixture slot')
    ledger['candidate_layout_scope'] = {
        'evidence_class': 'HOST_FIXTURE_ONLY',
        'parent_tokenizer_sha256': ledger['tokenizer_sha256'],
        'slot': slot,
        'build_and_capture_identity': 'inherited visitor fixture; not measured or linked with this tokenizer',
    }
    ledger['tokenizer_sha256'] = tok_sha
    ledger['tokenizer_cart_asset'] = {'rom_offset': rom_offset, 'bytes': len(blob)}
    ledger['tokenizer_cart_asset_sha256'] = sha(blob)
    return ledger


def sections(blob):
    """(count, merges, slots, byte_off, index_off, pool_off, hash_off) from the header."""
    import struct
    return struct.unpack_from('>8s7I', blob)[1:]


def byte_costs(vocab, blob):
    count, merges, slots, byte_off, index_off, pool_off, hash_off = sections(blob)
    emb = vocab * D_MODEL
    head = HEAD_RANK * (D_MODEL + vocab)
    return {
        'vocab': vocab, 'sc64_bytes': len(blob), 'merges': merges, 'hash_slots': slots,
        'byte_ids': 1024, 'index': pool_off - index_off,
        'pool': hash_off - pool_off, 'hash_table': slots * 16,
        'tail': len(blob) - hash_off - slots * 16,
        'emb_int4': emb // 2, 'emb_int8': emb,
        'head_int4': head // 2, 'head_int8': head,
        'resident_equiv': 1024 + (pool_off - index_off) + (hash_off - pool_off) + slots * 16,
        'cart_reader_ram': CART_STRUCT_BYTES,
    }


class Reader:
    def __init__(self, blob):
        self.blob = blob
        with tempfile.TemporaryDirectory(dir=SCRATCH) as tmp:
            lib = str(Path(tmp) / 'reader.dylib')
            subprocess.run(['cc', '-std=c11', '-Wall', '-Wextra', '-Werror', '-shared', '-fPIC',
                            str(ROOT / 'benchmarks/n64/g3_champ16k_runtime_v1/visitor_cart_reader.c'),
                            '-o', lib], check=True)
            self.dll = c.CDLL(lib)
        d = self.dll
        d.visitor_cart_init.argtypes = [c.POINTER(Cart), READ, c.c_void_p, c.c_uint32]
        d.visitor_cart_piece.argtypes = [c.POINTER(Cart), c.c_uint32, c.c_void_p,
                                         c.c_size_t, c.POINTER(c.c_size_t)]

        @READ
        def read(_, off, dst, n):
            if off + n > len(blob):
                return 0
            c.memmove(dst, blob[off:off + n], n)
            return 1
        self._read = read
        self.cart = Cart()
        if d.visitor_cart_init(c.byref(self.cart), read, None, len(blob)) != 1:
            raise SystemExit('reader init failed')
        self.buf, self.length = c.create_string_buffer(4096), c.c_size_t()

    def decode(self, ids):
        out = bytearray()
        for i in ids:
            if self.dll.visitor_cart_piece(c.byref(self.cart), i, self.buf, len(self.buf),
                                           c.byref(self.length)) != 1:
                raise SystemExit(f'piece {i} failed')
            out += self.buf.raw[:self.length.value]
        return bytes(out)


def heldout_lines(heldout_dir, n):
    """Deterministic unique nonempty strings from the sealed heldout files."""
    keys = {'panel391.jsonl': ('prompt', 'answer'),
            'fixed95_references.jsonl': ('question', 'neutral_reference'),
            'loop_eval_questions95.jsonl': ('question', 'prompt', 'text'),
            'blind_screen_128_prompts.jsonl': ('prompt', 'question', 'text')}
    seen, lines = set(), []
    for name, fields in keys.items():
        p = Path(heldout_dir) / name
        if not p.exists():
            continue
        for row in p.read_text().splitlines():
            doc = json.loads(row)
            for f in fields:
                t = doc.get(f)
                if isinstance(t, str) and t.strip() and t not in seen:
                    seen.add(t)
                    lines.append(t)
    if len(lines) < n:
        raise SystemExit(f'only {len(lines)} heldout lines, need {n}')
    return lines[:n]


def round_trip(tok_path, blob, lines):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tok_path))
    reader = Reader(blob)
    bad = ntok = nbytes = 0
    for k, line in enumerate(lines):
        ids = tok.encode(line, add_special_tokens=False).ids
        if k % 8 == 0:  # exercise the special-token ABI too: bos user ... eos
            ids = [0, 5] + ids + [1]
        want = tok.decode(ids, skip_special_tokens=False).encode()
        got = reader.decode(ids)
        ntok += len(ids)
        nbytes += len(got)
        bad += got != want
    return {'lines': len(lines), 'tokens': ntok, 'bytes': nbytes, 'mismatches': bad}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--heldout-dir', type=Path)
    ap.add_argument('--lines', type=int, default=1000)
    ap.add_argument('--rom-offset', type=int, default=None,
                    help='16-byte-aligned offset inside the solved visitor fixture slot')
    a = ap.parse_args()
    base = json.loads(BASE_LEDGER.read_text())
    rom_offset = a.rom_offset if a.rom_offset is not None else base['tokenizer_cart_asset']['rom_offset']
    a.out.mkdir(parents=True, exist_ok=True)
    lines = heldout_lines(a.heldout_dir, a.lines) if a.heldout_dir else None
    manifest, ok = {}, True
    for v in SIZES:
        tok_path = TOK_ROOT / str(v) / 'tokenizer.json'
        doc, blob = build_asset(tok_path)
        tok_sha = sha(tok_path.read_bytes())
        ledger = derived_ledger(tok_sha, blob, rom_offset)
        (a.out / f'tok{v}.t64tokc1').write_bytes(blob)
        (a.out / f'ledger_{v}.json').write_text(json.dumps(ledger, indent=1) + '\n')
        verdict = check_ledger(ledger)
        rec = {'tokenizer_sha256': tok_sha, 'asset_sha256': sha(blob), 'rom_offset': rom_offset,
               'layout_scope': ledger['candidate_layout_scope'],
               'costs': byte_costs(v, blob), 'check_ledger': verdict['verdict'],
               'errors': verdict['errors']}
        if lines:
            rec['round_trip'] = round_trip(tok_path, blob, lines)
            ok &= rec['round_trip']['mismatches'] == 0
        ok &= verdict['verdict'] != 'FAIL'
        manifest[str(v)] = rec
        print(v, rec['asset_sha256'][:16], len(blob), verdict['verdict'], rec.get('round_trip'))
    (a.out / 'manifest.json').write_text(json.dumps(manifest, indent=1) + '\n')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
