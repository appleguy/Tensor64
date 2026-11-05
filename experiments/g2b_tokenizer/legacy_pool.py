#!/usr/bin/env python3
"""Fit an explicitly provisional candidate on an old, train-role-only prefix.

Decode in memory from the pinned legacy export. Never write reconstructed text.
This is NOT SCO-873 admission; rerun on its actual TRAIN after it lands.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
from train import build_from_iterator, file_sha

EXPORT_SHA = "b8d7dd626243b90ba1c148cf0de45a2739438cd0e2a4648f8afc9d7e95f839a4"
TOKENIZER_SHA = "b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98"


def main(args):
    root, output = args.export, args.output
    manifest_path = root / "export_manifest.json"
    if file_sha(manifest_path) != EXPORT_SHA or file_sha(root / "tokenizer.json") != TOKENIZER_SHA:
        raise ValueError("unexpected historical export or tokenizer")
    manifest = json.loads(manifest_path.read_text())
    files = manifest["train_shards"]
    hmac_path = root / "train.doc_hmacs_sha256.txt"
    if file_sha(hmac_path) != manifest["output_file_sha256"][hmac_path.name]["sha256"]:
        raise ValueError("train membership sidecar changed")
    if not 0 < args.documents <= manifest["train"]["documents"]:
        raise ValueError("invalid prefix length")
    # Check all shards and EOS count before assigning document boundaries.
    eos_count = 0
    for shard in files:
        path = root / shard["filename"]
        if file_sha(path) != shard["sha256"]:
            raise ValueError("train shard hash mismatch")
        data = np.memmap(path, mode="r", dtype="<u2")
        if np.any(data >= 16384):
            raise ValueError("out-of-range ID")
        eos_count += int(np.count_nonzero(data == 0))
    if eos_count != manifest["train"]["documents"]:
        raise ValueError("EOS count differs from documented train membership")
    source = Tokenizer.from_file(str(root / "tokenizer.json"))
    if source.token_to_id("<|endoftext|>") != 0:
        raise ValueError("unexpected EOS ID")
    provenance = {"label": "HISTORICAL TRAIN PREFIX; NOT SCO-873 ADMITTED",
                  "manifest_sha256": EXPORT_SHA, "tokenizer_sha256": TOKENIZER_SHA,
                  "eligible_prefix_documents": args.documents, "old_excluded_documents": 297,
                  "known_residual": "178 legacy train / 4 validation hits unmapped; rights, English and split admission pending",
                  "membership_sidecar_sha256": file_sha(hmac_path)}

    def texts():
        yielded = 0
        carry = []
        content_hash = hashlib.sha256()
        byte_count = 0
        for shard in files:
            data = np.memmap(root / shard["filename"], mode="r", dtype="<u2")
            start = 0
            for end in np.flatnonzero(data == 0):
                carry.extend(data[start:int(end)].tolist())
                start = int(end) + 1
                if not carry:
                    raise ValueError("empty historical document")
                text = source.decode(carry, skip_special_tokens=False)
                if source.encode(text, add_special_tokens=False).ids != carry:
                    raise ValueError("historical source roundtrip failed")
                raw = text.encode("utf-8", "strict")
                content_hash.update(len(raw).to_bytes(8, "big"))
                content_hash.update(raw)
                byte_count += len(raw)
                yielded += 1
                carry = []
                yield text
                if yielded == args.documents:
                    provenance["length_prefixed_text_sha256"] = content_hash.hexdigest()
                    provenance["utf8_bytes"] = byte_count
                    return
            carry.extend(data[start:].tolist())
        raise ValueError("historical stream ended before prefix completed")

    receipt = build_from_iterator(texts(), output, provenance)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--documents", type=int, default=10000)
    main(p.parse_args())
