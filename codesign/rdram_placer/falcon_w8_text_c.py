"""Host differential of the C text frontend (falcon_w8_text.c + cart BPE) vs the pinned tokenizer.

Host proof only: compiled for the host CPU and driven by ctypes with an in-memory cart.
Not a guest, ROM or PI result.
"""
import argparse
import ctypes as c
from hashlib import sha256
import json
from pathlib import Path
import random
import struct
import subprocess
from tempfile import TemporaryDirectory

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

from benchmarks.n64.g3_champ16k_runtime_v1.visitor_cart_layout import build
from .audit_falcon_w8_prompt_table import ASSETS, MANIFEST_SHA, pinned
from .falcon_w8_encode_table import VISITOR, require
from .falcon_w8_text_fixture import BANK_SHA, CartBPE, TextFrontend, inputs

HERE = Path(__file__).parent
SOURCES = ("falcon_w8_text.c", "falcon_w8_text_encode.c", "falcon_w8_cart_bpe.c")
MAX = 1024


class Span(c.Structure):
    _fields_ = [("start", c.c_uint32), ("len", c.c_uint32), ("literal", c.c_int64)]


def load(out):
    so = Path(out) / "text.so"
    subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared",
                    "-I", str(VISITOR), "-I", str(HERE), str(VISITOR / "visitor_cart_reader.c"),
                    *[str(HERE / s) for s in SOURCES], "-o", str(so)], check=True)
    dll = c.CDLL(str(so))
    dll.fw8_text_segment.argtypes = [c.c_char_p, c.c_uint, c.POINTER(Span), c.c_uint, c.POINTER(c.c_uint)]
    dll.fw8_text_encode.argtypes = [c.c_void_p, c.c_char_p, c.c_uint, c.POINTER(c.c_uint32),
                                    c.c_uint, c.POINTER(c.c_uint)]
    return dll


def segment(dll, data, cap=MAX):
    spans = (Span * max(cap, 1))()
    n = c.c_uint(77)
    rc = dll.fw8_text_segment(data, len(data), spans, cap, c.byref(n))
    return rc, [(s.start, s.len, s.literal) for s in spans[:n.value]], n.value


def challenge(literals):
    lits = sorted(literals)
    yield from ["\\boxed{7}\\itemize", "\\itemize\\item", ">>ABSTRACT<<>>INTRODUCTION<<x",
                "ǅǅa", "ǅa", "AǅBa", "áÁb", "Ab́C", "́", "ÀÁẦ",
                "!!!a???\n\n/b", "...\r\n\r\n", "a \n b", " \n", "\n ", "x  \n\n  y", "a\t\t\tb", "   ",
                "  \u0085  　", "1١٢3", "١٢٣abc", "½²³①", "a/\n/b",
                "�﻿​‍", "\U0001f600\U0001f3fb", "ᴬᴮ", "ʰaʲ",
                "\U00010400\U00010428", "\U0010ffff", "￿", "\U0001d7ce9", "$+<=>^`|~", "a_b-c",
                "é" * 300, "a" * 1024, "́" * 500, " " * 1000, "1" * 600]
    for a in lits[:40]:
        for b in lits[40:80]:
            yield a + b
    for a in lits[::7]:
        yield a[:-1] + a
        yield "é" + a + "é" + a


def audit(model, bank_path, manifest_path):
    source = pinned(model / "tokenizer.json", ASSETS["tokenizer.json"])
    template = pinned(model / "chat_template.jinja", ASSETS["chat_template.jinja"])
    manifest = json.loads(pinned(manifest_path, MANIFEST_SHA))
    bank = pinned(bank_path, BANK_SHA)
    doc = json.loads(source)
    blob = build(doc, falcon_utf8_fixture=True)
    case = TextFrontend(doc)
    hf = Tokenizer.from_str(source.decode())
    renderer = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(template.decode())
    rng = random.Random(64020)
    # every scalar value in a classification-edge sweep, plus random mixes
    all_cp = [chr(i) for i in range(0x110000) if not 0xd800 <= i < 0xe000]
    atoms = ["aB", "中", " É", "3", "٩", "_", "+", "💥", "\r\n", "  ", "́", "ǅ", "ᴬ", " ",
             "/", "\\text", "<|im_end|>", "\\item", ">>ABSTRACT<<", "!", "?!", "\n", " ", "\t"]
    with TemporaryDirectory() as out:
        dll = load(out)
        bpe = CartBPE(dll, blob)
        ids = (c.c_uint32 * 1100)()
        n = c.c_uint()
        cases = tokens = spans_checked = 0
        digest = sha256()

        def check(text):
            nonlocal cases, tokens, spans_checked
            data = text.encode("utf-8")
            ref = hf.encode(text, add_special_tokens=False).ids
            if len(data) <= MAX:
                rc, got_spans, _ = segment(dll, data)
                require(rc == 0, f"segment rc {rc}: {text!r}")
                require(sum(s[1] for s in got_spans) == len(data) and
                        all(a[0] + a[1] == b[0] for a, b in zip(got_spans, got_spans[1:])),
                        f"spans not contiguous: {text!r}")
                have = [data[s:s + l] for s, l, lit in got_spans if lit < 0]
                spans_checked += len(got_spans)
                bpe.begin_prompt()
                rc = dll.fw8_text_encode(c.byref(bpe.cart), data, len(data), ids, 1100, c.byref(n))
                if rc == 0:
                    got = list(ids[:n.value])
                    require(got == ref, f"C ids mismatch {text!r}: {got} != {ref}")
                    tokens += len(got)
                else:  # only the documented 512-byte BPE span bound may reject
                    require(any(len(x) > 512 for x in have) and n.value == 0, f"unexpected rc {rc}: {text!r}")
                    return
            digest.update(json.dumps([text, ref], ensure_ascii=True).encode())
            cases += 1

        for t in inputs(case.ids):
            check(t)
        for t in challenge(case.ids):
            check(t)
        for i in range(0, len(all_cp), 64):  # every scalar value, 64 per case, in context
            check("a" + "".join(all_cp[i:i + 64]) + "B")
        for cp in all_cp:
            if ord(cp) % 3 == 0 or not cp.isalnum():
                check("aB" + cp + "Cd" if ord(cp) & 1 else " " + cp + "1")
        for _ in range(3000):
            check("".join(rng.choices(atoms + all_cp[:3000:97], k=rng.randint(1, 30))))
        # bank prompts
        counts = []
        for i, row in enumerate(manifest["prompts"]):
            render = renderer.render(messages=[{"role": "user", "content": row["text"]}],
                                     tools=None, add_generation_prompt=True)
            data = render.encode()
            require(render == row["rendered"], f"bank render {i}")
            bpe.begin_prompt()
            require(dll.fw8_text_encode(c.byref(bpe.cart), data, len(data), ids, 1100, c.byref(n)) == 0, "bank rc")
            got = list(ids[:n.value])
            _, *want = struct.unpack_from(f">{1 + 64}I", bank, struct.unpack_from(">7I", bank, 64)[2] + i * (52 + 256) + 48)
            require(got == row["token_ids"] == hf.encode(render, add_special_tokens=False).ids, f"bank ids {i}")
            counts.append(n.value)
        # malformed UTF-8, bounds, overflow
        bad = [b"\x80", b"\xc0\x80", b"\xc1\xbf", b"\xe0\x80\x80", b"\xed\xa0\x80", b"\xf0\x80\x80\x80",
               b"\xf4\x90\x80\x80", b"\xf5\x80\x80\x80", b"\xff", b"a\xe2\x82", b"\xe2\x82\xac\xe2", b"ok\xc3"]
        for b in bad:
            rc, _, cnt = segment(dll, b)
            require(rc == 1 and cnt == 0, f"malformed accepted {b!r}")
            require(dll.fw8_text_encode(c.byref(bpe.cart), b, len(b), ids, 1100, c.byref(n)) == 1, "encode malformed")
        require(segment(dll, b"a" * 1025)[0] == 2, "overlong input accepted")
        require(segment(dll, b"a" * 1024)[0] == 0, "max input rejected")
        require(segment(dll, b"")[0:3:2] == (0, 0), "empty input")
        # span capacity: one-short must fail without reporting spans
        data = b"ab, cd 12"
        rc, full, total = segment(dll, data)
        require(rc == 0 and total > 2, "capacity baseline")
        rc, _, cnt = segment(dll, data, total - 1)
        require(rc == 3 and cnt == 0, "span overflow not rejected")
        require(segment(dll, data, total)[0] == 0, "exact capacity rejected")
        # id capacity
        require(dll.fw8_text_encode(c.byref(bpe.cart), b"ab, cd", 6, ids, 1, c.byref(n)) == 3 and n.value == 0,
                "id overflow not rejected")
        return {
            "scope": "host-compiled C frontend + C cart BPE vs pinned HF tokenizer; not guest, ROM or PI proof",
            "tokenizer_sha256": ASSETS["tokenizer.json"], "bank_sha256": BANK_SHA,
            "header_sha256": sha256((HERE / "falcon_w8_text_tables.h").read_bytes()).hexdigest(),
            "cases": cases, "case_tokens": tokens, "spans_checked": spans_checked,
            "case_rows_sha256": digest.hexdigest(), "bank_prompt_counts": counts,
            "malformed_rejected": len(bad), "max_input_bytes": MAX,
        }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "bank", "manifest"):
        cli.add_argument(name, type=Path)
    a = cli.parse_args()
    print(json.dumps(audit(a.model, a.bank, a.manifest), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
