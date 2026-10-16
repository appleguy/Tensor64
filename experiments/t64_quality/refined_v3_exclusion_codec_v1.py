#!/usr/bin/env python3
"""Compact, git-safe transport of the refined_v3 policy-exclusion list (no SHAs, no text): sorted doc INDICES into each
compiled doc_spans file, delta+varint+zlib+base64.  The WRX80 side rebuilds the exact SHA-pinned JSON from its own copy of the
immutable refined_v2 doc_spans and verifies the rebuilt file against the pinned SHA-256 (fails closed).

  encode: refined_v3_exclusion_codec_v1.py encode --list LIST.json --spans-dir DIR --out FILE.b64
  decode: refined_v3_exclusion_codec_v1.py decode --in FILE.b64 --spans-dir DIR --out LIST.json --expect-sha256 HEX
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import zlib
from pathlib import Path

SPLITS = (("train", "train_general"), ("val", "val_general"))


def _varints(xs):
    out = bytearray(); prev = 0
    for x in xs:
        d = x - prev; prev = x
        while d >= 0x80:
            out.append((d & 0x7F) | 0x80); d >>= 7
        out.append(d)
    return bytes(out)


def _unvarints(b):
    xs, cur, shift, prev = [], 0, 0, 0
    for c in b:
        cur |= (c & 0x7F) << shift
        if c & 0x80:
            shift += 7
        else:
            prev += cur; xs.append(prev); cur, shift = 0, 0
    return xs


def _index(spans_dir: Path, split_file: str):
    shas = []
    with (spans_dir / f"{split_file}.doc_spans.jsonl").open() as f:
        for l in f:
            shas.append(json.loads(l)["sha256"])
    return shas


def encode(list_json: Path, spans_dir: Path) -> str:
    data = json.loads(list_json.read_text())
    payload = {"schema": data["schema"], "rule_version": data["rule_version"], "corpus_manifest_sha256": data["corpus_manifest_sha256"]}
    for split, sf in SPLITS:
        pos = {h: i for i, h in enumerate(_index(spans_dir, sf))}
        idx = sorted(pos[h] for h in data[split]["general"])
        payload[split] = base64.b64encode(zlib.compress(_varints(idx), 9)).decode()
        payload[split + "_n"] = len(idx)
    return json.dumps(payload, sort_keys=True)


def decode(blob: str, spans_dir: Path) -> bytes:
    p = json.loads(blob)
    out = {"schema": p["schema"], "rule_version": p["rule_version"], "corpus_manifest_sha256": p["corpus_manifest_sha256"]}
    for split, sf in SPLITS:
        shas = _index(spans_dir, sf)
        idx = _unvarints(zlib.decompress(base64.b64decode(p[split])))
        if len(idx) != p[split + "_n"]:
            raise RuntimeError("index count mismatch")
        out[split] = {"general": sorted(shas[i] for i in idx)}
    return (json.dumps(out, sort_keys=True, separators=(",", ":")) + "\n").encode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["encode", "decode"])
    ap.add_argument("--list", type=Path); ap.add_argument("--in", dest="inp", type=Path)
    ap.add_argument("--spans-dir", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--expect-sha256", default="")
    a = ap.parse_args()
    if a.mode == "encode":
        a.out.write_text(encode(a.list, a.spans_dir) + "\n")
    else:
        raw = decode(a.inp.read_text(), a.spans_dir)
        if hashlib.sha256(raw).hexdigest() != a.expect_sha256:
            raise SystemExit("rebuilt list SHA mismatch: " + hashlib.sha256(raw).hexdigest())
        a.out.write_bytes(raw)
        print("OK", a.out, a.expect_sha256)


if __name__ == "__main__":
    main()
