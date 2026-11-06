"""Use the actual Rust tokenizers Python binding as the independent oracle.
Python stays because this library supplies the tokenizer-of-record behavior.
No model, training, GPU, corpus or lockbox access.
"""
import json
from pathlib import Path
import subprocess
import sys
from tokenizers import Tokenizer

repo, tokenizer, binary, output = map(Path, sys.argv[1:])
tok = Tokenizer.from_file(str(tokenizer))
menu = json.loads((repo / "persona/ultra/convention_v1/booth_menu.json").read_text())["questions"]
cases = [q["text"] for q in menu] + ["I'm here.\n\n Why?", "foo  bar\t baz", "  space", "12345, it's fine!", "end  "]
rows = []
for text in cases:
    got = list(map(int, subprocess.check_output([str(binary), text], text=True).split()))
    expected = tok.encode(text, add_special_tokens=False).ids
    if got != expected:
        raise AssertionError((text, got, expected))
    rows.append({"text": text, "ids": got})
# Non-ASCII input deliberately uses individual byte IDs; lossless round trip.
text = "日本語 café 🚀"
got = list(map(int, subprocess.check_output([str(binary), text], text=True).split()))
if tok.decode(got) != text:
    raise AssertionError("byte fallback lost bytes")
output.write_text(json.dumps({"evidence_class": "HOST", "menu_matches": 24, "extra_ascii_matches": 5, "non_english_byte_roundtrip": True, "cases": rows}, indent=2) + "\n")
print("PASS: 24 booth questions + 5 ASCII edge cases match tokenizer; non-English byte fallback round-trips")
