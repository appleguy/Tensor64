"""Shared helpers for the teacher-on-our-tokenizer workstream (Stage 0).

Both our frozen 8K tokenizer and the Qwen3.5/Olmo-3 tokenizers are byte-level BPE, so a vocab
string is the GPT-2 byte->unicode image of its raw bytes. Two tokens are the *same string* iff
their vocab strings are identical.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer


def bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


_B2U = bytes_to_unicode()
_U2B = {u: b for b, u in _B2U.items()}


def token_bytes(tok_str: str) -> bytes | None:
    """Raw bytes of a byte-level vocab string, or None if it is not purely byte-level (a special token)."""
    try:
        return bytes(_U2B[c] for c in tok_str)
    except KeyError:
        return None


def bytes_to_token_str(b: bytes) -> str:
    return "".join(_B2U[x] for x in b)


def sha256_file(p: str | Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(8 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def vocab_strings(tokenizer_json: str | Path) -> dict[str, int]:
    """token string -> id for the BPE vocab plus added tokens (added tokens win on a clash)."""
    d = json.loads(Path(tokenizer_json).read_text(encoding="utf-8"))
    v = dict(d["model"]["vocab"])
    for a in d.get("added_tokens", []):
        v[a["content"]] = a["id"]
    return v


def load_tokenizer(tokenizer_json: str | Path) -> Tokenizer:
    return Tokenizer.from_file(str(tokenizer_json))


def read_jsonl_texts(p: str | Path) -> list[str]:
    return [json.loads(l)["text"] for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def special_strings(tokenizer_json: str | Path) -> set[str]:
    d = json.loads(Path(tokenizer_json).read_text(encoding="utf-8"))
    return {a["content"] for a in d.get("added_tokens", []) if a.get("special")}
