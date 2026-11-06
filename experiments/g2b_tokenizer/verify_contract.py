#!/usr/bin/env python3
"""Check the actual fitted tokenizer's byte alphabet and candidate template."""
import argparse
import json
from pathlib import Path
from tokenizers import Tokenizer
from train import CONTROLS, byte_alphabet, file_sha


def check(tokenizer, id_map, output):
    tok = Tokenizer.from_file(str(tokenizer))
    tok.encode_special_tokens = True
    mapping = json.loads(id_map.read_text())
    if tok.get_vocab_size() != 16384 or tok.model.unk_token is not None:
        raise ValueError("vocabulary or UNK mismatch")
    controls = [tok.token_to_id(x) for x in CONTROLS]
    if controls != list(range(9)):
        raise ValueError("control mismatch")
    ids = mapping["byte_ids_by_value"]
    alphabet = byte_alphabet()
    inverse = {glyph: byte for byte, glyph in alphabet.items()}
    if len(set(ids)) != 256 or bytes(inverse[tok.id_to_token(i)] for i in ids) != bytes(range(256)):
        raise ValueError("byte alphabet mismatch")
    fixtures = ["", "\x00\r\n\t", "café 你好 🌍", "# markdown\n```code```", *CONTROLS]
    fixtures += [chr(i) for i in range(256)]
    for text in fixtures:
        encoded = tok.encode(text, add_special_tokens=False).ids
        if any(i in controls for i in encoded) or tok.decode(encoded, skip_special_tokens=False) != text:
            raise ValueError("literal control injection or UTF-8 roundtrip failure")
    # Controls are inserted as IDs; ordinary strings never pass through special recognition.
    encode = lambda s: tok.encode(s, add_special_tokens=False).ids
    chat = [0, 4] + encode("system") + [2, 5] + encode("user <|t64_eos|>") + [2, 6] + encode("answer") + [1]
    if [x for x in chat if x in controls] != [0, 4, 2, 5, 2, 6, 1]:
        raise ValueError("template controls mismatch")
    result = {"status": "UNCLEAN; candidate template pending prereg freeze", "tokenizer_sha256": file_sha(tokenizer),
              "vocab_size": 16384, "unk_token": None, "byte_bases": 256,
              "byte_alphabet_mapping": "PASS", "valid_utf8_fixtures": len(fixtures),
              "literal_control_injection": "PASS", "candidate_template_controls": "PASS",
              "raw_invalid_utf8": "byte alphabet maps all byte values; string decoder only promises valid UTF-8"}
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--id-map", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    check(a.tokenizer, a.id_map, a.output)
