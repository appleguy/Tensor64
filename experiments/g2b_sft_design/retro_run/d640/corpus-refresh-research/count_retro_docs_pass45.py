#!/usr/bin/env python3
"""Recount pass-45 retro prose candidates using frozen D640 8K tokenizer."""
from pathlib import Path
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
TOK = Path("/Volumes/NVM/Tensor64-Private/working/d640-8k-frozen/tokenizer.json")
TOKENIZER_SHA256 = "27ac228a3eb01c8935f70d715d4c0550a16afb563325157b7bf3e5742919c611"
t = Tokenizer.from_file(str(TOK))
for name, paths in [
    ("Learn6502 CC-BY tutorial raw MDX", [ROOT / "sources/S324.source"]),
    ("Prog8 GPL manual extracted text", [ROOT / "sources/S327.txt"]),
    ("MAME archived CC0 docs raw RST", sorted((ROOT / "sources/S328-mame-docs/source").rglob("*.rst"))),
]:
    text = "\n".join(p.read_text(errors="replace") for p in paths)
    print(f"{name}\tfiles={len(paths)}\tchars={len(text)}\tD640_tokens={len(t.encode(text).ids)}\ttokenizer_sha256={TOKENIZER_SHA256}")
