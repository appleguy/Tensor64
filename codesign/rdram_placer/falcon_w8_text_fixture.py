"""Differential Falcon raw-text prototype: host Unicode split + C cart BPE.

Not a guest encoder. The host fixture uses Python regex and an in-memory
cart callback; it rejects spans above the prototype's limit, never truncates.
"""
import argparse
from collections import Counter
import ctypes as c
from hashlib import sha256
import json
from pathlib import Path
import random
import string
import struct
import subprocess
from tempfile import TemporaryDirectory

from jinja2.sandbox import ImmutableSandboxedEnvironment
import regex
from tokenizers import Tokenizer

from benchmarks.n64.g3_champ16k_runtime_v1.visitor_cart_layout import build
from .audit_falcon_w8_prompt_table import ASSETS, MANIFEST_SHA, pinned
from .falcon_w8_encode_table import Cart, READ, VISITOR, require
from codesign.event_sim.falcon_w8_source_tick import BANK_SHA

PARITY_SHA = "4acd2eb16ab8518aa2de8318e31b1abe1a62f5d5a6e66e797ff50cb3577416b1"


class TextFrontend:
    def __init__(self, doc):
        punct = r'[\p{P}' + regex.escape(string.punctuation) + r']+'
        self.punct = regex.compile(punct)
        spec = doc["pre_tokenizer"]["pretokenizers"]
        pat = spec[1]["pattern"]["Regex"]
        self.split = regex.compile(pat)
        self.digits = regex.compile(r"[0-9]")
        self.ids = {row["content"]: row["id"] for row in doc["added_tokens"]}
        self.literals = regex.compile("|".join(regex.escape(x) for x in
                                             sorted(self.ids, key=lambda x: (-len(x), x))))

    @staticmethod
    def isolate(pattern, value):
        off = 0
        for found in pattern.finditer(value):
            if off != found.start():
                yield value[off:found.start()]
            yield found.group()
            off = found.end()
        if off < len(value):
            yield value[off:]

    def encode(self, text, bpe):
        out = []
        for x in self.isolate(self.literals, text):
            if x in self.ids:
                out.append(self.ids[x])
                continue
            for fragment in self.isolate(self.punct, x):
                for word in self.isolate(self.split, fragment):
                    # Falcon's ByteLevel remapping preserves ASCII digit
                    # characters and maps no other byte to [0-9].
                    for segment in self.isolate(self.digits, word):
                        out.extend(bpe(segment.encode("utf-8")))
        return out


class CartBPE:
    def __init__(self, dll, blob, request_trace=None):
        self.cart = Cart()
        self.sizes = Counter()
        self.max_segment_bytes = 0

        @READ
        def fetch(_, off, dest, n):
            if off + n > len(blob):
                return 0
            self.sizes[n] += 1
            if request_trace is not None:
                request_trace.append((off, n))
            c.memmove(dest, blob[off:off + n], n)
            return 1

        self.callback = fetch
        dll.visitor_cart_init.argtypes = [c.POINTER(Cart), READ, c.c_void_p, c.c_uint32]
        dll.fw8_bpe_segment.argtypes = [c.POINTER(Cart), c.c_char_p, c.c_uint,
                                       c.POINTER(c.c_uint32), c.c_uint]
        dll.fw8_bpe_segment.restype = c.c_uint
        self.fn = dll.fw8_bpe_segment
        require(dll.visitor_cart_init(c.byref(self.cart), fetch, None, len(blob)) == 1, "cart init")

    def begin_prompt(self):
        self.sizes.clear()
        self.cart.cached_block = 0xffffffff

    def __call__(self, span):
        self.max_segment_bytes = max(self.max_segment_bytes, len(span))
        output = (c.c_uint32 * 512)()
        n = self.fn(c.byref(self.cart), span, len(span), output, len(output))
        require(n != 0, "cart BPE rejected span; input must be UTF-8 and span 1..512 bytes")
        return list(output[:n])


def inputs(literals):
    yield from ["", "  ", "aB123 ABCWord fooBAR", "‘A’+$^/wow 😄",
                "a\r\n  ABC  ", "中、Élan٣４, Devanagari: नमस्ते१२", "a\0a\x01\x1f\x85z",
                "a\u00a0b\u2002c\u2028d\u3000e", "aᴬb 𐐀 Łódź a\u0301",
                "def f(x):\n\treturn x += 10", "\\boxed{7} \\itemize \\item",
                "a" * 511, "a" * 512]
    for lit in literals:
        yield f"x{lit}É{lit}:1"
    rng = random.Random(64019)
    atoms = ["aB", "中", " É", "3", "１２", "٩", "_", "+", "💥", "\r\n", "  ", '\u0301',
             "ǅ", "ᴬ", "\u00a0", "\u2028", "€", "’", "/", "\0", "\\text", "\\boxed", "<|im_end|>"]
    for _ in range(384):
        yield "".join(rng.choices(atoms, k=rng.randint(1, 25)))


def verify_retained_input(record, seq):
    require(record["bank_sha256"] == BANK_SHA and
            record["prompt_marker"] == {"index": 1, "tokens": len(seq)} and
            record["prompt_ids"] == seq and
            record["context"] == 64 and len(seq) <= record["max_prompt"] and
            record["max_new"] == record["ids_match"] == record["crc_match"] == 32,
            "raw-text IDs do not bind to the previously qualified untruncated sampler input")


def audit(model, bank_path, manifest_path, parity_path):
    source = pinned(model / "tokenizer.json", ASSETS["tokenizer.json"])
    template = pinned(model / "chat_template.jinja", ASSETS["chat_template.jinja"])
    manifest = json.loads(pinned(manifest_path, MANIFEST_SHA))
    bank = pinned(bank_path, BANK_SHA)
    parity = json.loads(pinned(parity_path, PARITY_SHA))
    require(manifest["bank"]["sha256"] == BANK_SHA, "manifest bank pin")
    doc = json.loads(source)
    blob = build(doc, falcon_utf8_fixture=True)
    case = TextFrontend(doc)
    hf = Tokenizer.from_str(source.decode())
    renderer = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(template.decode())
    with TemporaryDirectory() as out:
        so = Path(out) / "cart_bpe.so"
        subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared",
                        "-I", str(VISITOR), str(VISITOR / "visitor_cart_reader.c"),
                        str(Path(__file__).with_name("falcon_w8_cart_bpe.c")), "-o", str(so)], check=True)
        bpe = CartBPE(c.CDLL(str(so)), blob)
        case_count = token_count = 0
        rows = sha256()
        for value in inputs(case.ids):
            got = case.encode(value, bpe)
            ref = hf.encode(value, add_special_tokens=False).ids
            require(got == ref, f"text differential mismatch at case {case_count}: {value!r}")
            rows.update(json.dumps([value, got], ensure_ascii=True, separators=(",", ":")).encode() + b"\n")
            case_count += 1
            token_count += len(got)
        _, _, pos, count, _, _, width = struct.unpack_from(">7I", bank, 64)
        require(count == len(manifest["prompts"]) == 4 and width == 64, "bank prompt geometry")
        counts, reads, digest = [], [], sha256()
        stride = 52 + 4 * width
        for i, row in enumerate(manifest["prompts"]):
            render = renderer.render(messages=[{"role": "user", "content": row["text"]}],
                                     tools=None, add_generation_prompt=True)
            bpe.begin_prompt()
            got = case.encode(render, bpe)
            reads.append(dict(sorted(bpe.sizes.items())))
            n, *ids = struct.unpack_from(f">{width + 1}I", bank, pos + i * stride + 48)
            require(render == row["rendered"] and len(got) == n and got == row["token_ids"] and
                    got == ids[:n] == hf.encode(render, add_special_tokens=False).ids and not any(ids[n:]),
                    f"bank prompt {i} text / IDs / padding")
            if i == 1:
                verify_retained_input(parity, got)
            counts.append(n)
            digest.update(struct.pack(f">{n + 1}I", n, *got))
        for bad in (b"", b"\xc0", b"\xf5", b"a" * 513):
            target = (c.c_uint32 * 512)()
            require(bpe.fn(c.byref(bpe.cart), bad, len(bad), target, len(target)) == 0,
                    "unsupported BPE fixture span was accepted")
        target = (c.c_uint32 * 1)(0xdeadbeef)
        require(bpe.fn(c.byref(bpe.cart), b"ab", 2, target, 0) == 0 and
                target[0] == 0xdeadbeef, "BPE capacity failure modified output")
        return {
            "scope": "host Python text segmentation and real C cart BPE; not guest or PI parity",
            "tokenizer_sha256": ASSETS["tokenizer.json"], "chat_template_sha256": ASSETS["chat_template.jinja"],
            "cart_asset_sha256": sha256(blob).hexdigest(), "bank_sha256": BANK_SHA,
            "bank_manifest_sha256": MANIFEST_SHA,
            "cases": case_count, "case_tokens": token_count, "case_rows_sha256": rows.hexdigest(),
            "bank_prompt_counts": counts, "bank_input_id_tape_sha256": digest.hexdigest(),
            "retained_testfs_parity_sha256": PARITY_SHA,
            "retained_testfs_input_index": 1,
            "bank_prompt_mock_c_read_histograms": reads,
            "max_test_segment_bytes": bpe.max_segment_bytes,
        }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "bank", "manifest", "retained_parity"):
        cli.add_argument(name, type=Path)
    a = cli.parse_args()
    print(json.dumps(audit(a.model, a.bank, a.manifest, a.retained_parity), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
