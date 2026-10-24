#!/usr/bin/env python3
"""Pinned synthetic UTF-8 byte-span fixtures, not excerpts of Private training text.

A token's 'span' indexes the *emitted* byte stream. On Unicode-normalisation
drift, emitted bytes are different; source-byte alignment is marked invalid.
"""
from __future__ import annotations
import argparse
import itertools
import json
from pathlib import Path

from tokenizers import Tokenizer
from tt_common import sha256_file, token_bytes
from teacher_sp_p1_map import FALLBACK


def stimulus():
    fixed = [
        "a", "A quick brown fox.", "Hello, world!", "the", "  leading", " leading",
        " ", "  ", "   ", "      ", "\t", "\t\t", "\n", "\n\n",
        "\r\n", "\r\n\r\n", " \n ", " \t  ", "\tstart", "\nstart",
        "end  ", "a b", "a  b", "a\n\nb", "a\tb", "a\r\nb",
        "0123456789", "000000", "1,000.00", "3.1415926535", "-7.0e+10",
        "https://example.org", "https://a.b/foo?x=1&y=2#frag",
        "user+alias@example.org", "192.168.0.1:8080",
        "def f(x): return x * 2", "if(x){return 0;}", "a_b__c.d/e",
        ":::://????!!!!!", ".,;:!?()[]{}<>", "|| && -> =>",
        "'double' \"quotes\" \\ path", "```python\nprint(1)\n```",
        "🐙", "🧪🚀", "👩‍💻", "👨‍👩‍👧‍👦", "🇺🇸🇯🇵", "☃️", "❤️",
        "北京", "中文测试", "東京タワー", "かなカナ", "한글 테스트",
        "مرحبا", "שלום עולם", "नमस्ते", "café", "naïve",
        "e\u0301", "é", "A\u0308", "a\u0327\u0301", "\u200d",
        "\u200bspace", "𝔘𝔫𝔦𝔠𝔬𝔡𝔢", "💩!", "©®™",
        "f\u0308", "\ufeffBOM", "àéîöü", "a🙂b🙂c",
        "€€€", "a€b", "aéz", "₿ and ₹", "🌈\u200d🌈",
        "space at end ", " 123", " foo\n", "\n  foo",
    ]
    fixed.extend(f"prefix-{i:02d} / {i * 137}  / suffix!" for i in range(16))
    assert len(set(fixed)) == len(fixed) and len(fixed) >= 60
    return fixed


def emitted_bytes(tokenizer: Tokenizer, kind: str, ids: list[int]) -> list[bytes]:
    out = []
    for tid in ids:
        piece = tokenizer.id_to_token(int(tid))
        if kind == "sp":
            m = FALLBACK.fullmatch(piece)
            b = bytes((int(m.group(1), 16),)) if m else piece.replace("▁", " ").encode("utf8")
        else:
            b = token_bytes(piece)
            if b is None:
                raise ValueError(f"unexpected control token {tid}:{piece!r}")
        out.append(b)
    return out


def spans_for(tok, kind: str, text: str) -> dict:
    ids = tok.encode(text, add_special_tokens=False).ids
    parts = emitted_bytes(tok, kind, ids)
    end = list(itertools.accumulate(map(len, parts)))
    starts = [0] + end[:-1]
    raw = b"".join(parts)
    return dict(spans=[[int(i), a, b] for i, a, b in zip(ids, starts, end)],
                emitted_hex=raw.hex() if raw != text.encode("utf8") else None,
                roundtrip=raw == text.encode("utf8"),
                end_offsets=end)


def make(teacher_paths: dict[str, Path], student_paths: dict[str, Path]) -> dict:
    teachers = {k: Tokenizer.from_file(str(p)) for k, p in teacher_paths.items()}
    students = {k: Tokenizer.from_file(str(p)) for k, p in student_paths.items()}
    kinds = {k: "sp" if k.lower().startswith("gemma") else "bytelevel" for k in teachers}
    entries = []
    for s in stimulus():
        tr = {k: spans_for(tok, kinds[k], s) for k, tok in teachers.items()}
        st = {k: spans_for(tok, "bytelevel", s) for k, tok in students.items()}
        align = {}
        for tkey, trow in tr.items():
            for skey, srow in st.items():
                key = tkey + "/" + skey
                good = trow["roundtrip"] and srow["roundtrip"]
                aligned = [x for x in srow["end_offsets"] if x in set(trow["end_offsets"])] if good else []
                align[key] = dict(valid=good, aligned_student_ends=aligned,
                                  fraction=len(aligned) / len(srow["end_offsets"]) if good and srow["end_offsets"] else None)
        entries.append(dict(text=s, teachers=tr, students=st, alignment=align))
    return dict(schema="xtok-spans-v1", interpretation="synthetic token-string byte spans; not marginalisation or probability mass",
                teachers={k: dict(sha256=sha256_file(p), kind=kinds[k]) for k, p in teacher_paths.items()},
                students={k: dict(sha256=sha256_file(p)) for k, p in student_paths.items()},
                cases=entries)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", action="append", required=True, help="label=/abs/path/tokenizer.json")
    ap.add_argument("--student", action="append", required=True, help="label=/abs/path/tokenizer.json")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    split = lambda xs: {k: Path(p) for k, p in (arg.split("=", 1) for arg in xs)}
    fixture = make(split(args.teacher), split(args.student))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(fixture, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(f"fixture cases={len(fixture['cases'])} teacher-tokenizers={len(fixture['teachers'])} students={len(fixture['students'])}")


if __name__ == "__main__":
    main()
