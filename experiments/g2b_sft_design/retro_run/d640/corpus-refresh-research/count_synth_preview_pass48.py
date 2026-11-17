#!/usr/bin/env python3
"""Count a small public SYNTH rows-API preview under the frozen D640 tokenizer."""
import json
from pathlib import Path
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "sources/S349.rows.json"
TOK = Path("/Volumes/NVM/Tensor64-Private/working/d640-8k-frozen/tokenizer.json")
TOKENIZER_SHA256 = "27ac228a3eb01c8935f70d715d4c0550a16afb563325157b7bf3e5742919c611"
tokenizer = Tokenizer.from_file(str(TOK))
rows = [item["row"] for item in json.loads(DATA.read_text())["rows"]]
for name, fields in [
    ("query+reason+answer", ("query", "synthetic_reasoning", "synthetic_answer")),
    ("query+seed+reason+answer", ("query", "query_seed_text", "synthetic_reasoning", "synthetic_answer")),
]:
    counts = [len(tokenizer.encode("\n".join(row.get(k) or "" for k in fields)).ids) for row in rows]
    print(f"{name}\trows={len(counts)}\ttokens={sum(counts)}\tmean={sum(counts)/len(counts):.2f}\ttokenizer_sha256={TOKENIZER_SHA256}")
