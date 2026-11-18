"""Host-only SC64 encoder-table fixture for the exact Falcon W8 tokenizer.

This proves table contents through the real C reader, not a text encoder,
ROM link, PI timing or a change to the bank's decode-only display contract.
"""
import argparse
from collections import Counter
import ctypes as c
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from benchmarks.n64.g3_champ16k_runtime_v1.test_visitor_cart_reader import Cart, READ
from benchmarks.n64.g3_champ16k_runtime_v1.visitor_cart_layout import build
from benchmarks.n64.generate_tokenizer_asset import bytelevel_decoder

TOKENIZER_SHA = "7f4447f316d59461f0e642b4d01c2413bdfad5def8fe20178a937f35b2eb804a"
ROOT = Path(__file__).resolve().parents[2]
VISITOR = ROOT / "benchmarks/n64/g3_champ16k_runtime_v1"
VISITOR_SLOT = Path(__file__).parent / "visitor_layout_v2/solved_ledger_v2.json"
INVALID_UTF8_BYTES = [0xc0, 0xc1, *range(0xf5, 0x100)]


def require(ok, what):
    if not ok:
        raise ValueError(what)


def verify(path):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == TOKENIZER_SHA, "not the pinned Falcon tokenizer")
    doc = json.loads(raw)
    blob = build(doc, falcon_utf8_fixture=True)
    require(blob == build(doc, falcon_utf8_fixture=True), "nondeterministic asset")
    model = doc["model"]
    vocab = model["vocab"]
    added = {x["content"]: x for x in doc["added_tokens"]}
    decode = bytelevel_decoder()
    read_sizes = Counter()

    @READ
    def fetch(_, off, dest, n):
        if off + n > len(blob):
            return 0
        read_sizes[n] += 1
        c.memmove(dest, blob[off:off + n], n)
        return 1

    with TemporaryDirectory() as tmp:
        so = Path(tmp) / "reader.so"
        subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror",
                        "-shared", "-fPIC", str(VISITOR / "visitor_cart_reader.c"),
                        "-o", str(so)], check=True)
        lib = c.CDLL(str(so))
        pcart, pu32 = c.POINTER(Cart), c.POINTER(c.c_uint32)
        lib.visitor_cart_init.argtypes = [pcart, READ, c.c_void_p, c.c_uint32]
        lib.visitor_cart_byte_id.argtypes = [pcart, c.c_uint8, pu32]
        lib.visitor_cart_piece.argtypes = [pcart, c.c_uint32, c.c_void_p, c.c_size_t,
                                         c.POINTER(c.c_size_t)]
        lib.visitor_cart_special_id.argtypes = [pcart, c.c_uint32, pu32]
        lib.visitor_cart_pair.argtypes = [pcart, c.c_uint32, c.c_uint32, pu32, pu32]
        cart = Cart()
        ctx = c.byref(cart)
        require(lib.visitor_cart_init(ctx, fetch, None, len(blob)) == 1, "reader init")
        ident, rank, n = c.c_uint32(), c.c_uint32(), c.c_size_t()
        out, rank_out = c.byref(ident), c.byref(rank)
        missing = []
        for char, byte in decode.items():
            ok = lib.visitor_cart_byte_id(ctx, byte, out)
            if not ok:
                missing.append(byte)
            require((ok, ident.value) == (1, vocab[char]) if char in vocab
                    else (ok, ident.value) == (0, 0xffffffff), f"byte ID {byte}")
        require(sorted(missing) == INVALID_UTF8_BYTES, "missing UTF-8 byte coverage")

        buf = c.create_string_buffer(512)
        for text, i in vocab.items():
            want = text.encode() if text in added else bytes(decode[x] for x in text)
            ok = lib.visitor_cart_piece(ctx, i, buf, len(buf), c.byref(n))
            require(ok == 1 and buf.raw[:n.value] == want, f"piece {i}")
        for j, tok in enumerate(added.values()):
            ok = lib.visitor_cart_special_id(ctx, j, out)
            require(ok == 1 and ident.value == tok["id"], f"literal ID {j}")

        cold = Counter()
        keys = set()
        for r, (a, b) in enumerate(model["merges"]):
            k = (vocab[a], vocab[b])
            keys.add(k)
            before = read_sizes[512]
            cart.cached_block = 0xffffffff
            ok = lib.visitor_cart_pair(ctx, *k, out, rank_out)
            require((ok, ident.value, rank.value) == (1, vocab[a + b], r), f"merge {r}")
            cold[read_sizes[512] - before] += 1

        for a, b in ((0, 0), (cart.count - 1, cart.count - 1)):
            require((a, b) not in keys, "fixture pair must be absent")
            require(lib.visitor_cart_pair(ctx, a, b, out, rank_out) == 0, f"absent {a},{b}")

    visitor_bytes = json.loads(VISITOR_SLOT.read_text())["tokenizer_cart_asset"]["bytes"]
    return {
        "scope": "host C reader; no text encoder, ROM link or PI run",
        "tokenizer_sha256": TOKENIZER_SHA,
        "asset_sha256": sha256(blob).hexdigest(),
        "asset_bytes": len(blob),
        "asset_aligned_bytes": (len(blob) + 15) & -16,
        "existing_visitor_fixture_slot_bytes": visitor_bytes,
        "existing_visitor_fixture_slot_overflow_bytes": len(blob) - visitor_bytes,
        "vocab_pieces_verified": len(vocab),
        "literal_added_ids_verified": len(added),
        "ordinary_added_ids": sum(not x["special"] for x in added.values()),
        "byte_ids_verified": 256 - len(missing),
        "invalid_utf8_byte_sentinels_verified": sorted(missing),
        "merge_rows_verified": len(keys),
        "cold_hash_pages_per_present_merge_histogram": dict(sorted(cold.items())),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer_json", type=Path)
    a = p.parse_args()
    print(json.dumps(verify(a.tokenizer_json), indent=2))


if __name__ == "__main__":
    main()
