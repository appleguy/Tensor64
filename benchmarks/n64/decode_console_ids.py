#!/usr/bin/env python3
"""Decode console result.json ids to text: decode_console_ids.py RESULT_JSON TOKENIZER_DIR OUT_TXT (run with the model's venv python)."""
import json, sys
from transformers import AutoTokenizer
r = json.load(open(sys.argv[1]))
ids = [t[1] for t in r["tokens"]]
t = AutoTokenizer.from_pretrained(sys.argv[2])
open(sys.argv[3], "w").write(t.decode(ids) + "\n")
print(len(ids), "ids ->", sys.argv[3])
