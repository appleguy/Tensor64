#!/usr/bin/env python3
"""Round-trip and throughput check; DEV-only fertility for named baselines."""
import argparse
import hashlib
import json
import time
from pathlib import Path
from tokenizers import Tokenizer
from train import file_sha


def main(args):
    paths = {"candidate": args.tokenizer}
    for item in args.baseline:
        name, path = item.split("=", 1)
        if not name or name in paths:
            raise ValueError("baseline names must be unique and cannot be candidate")
        paths[name] = Path(path)
    toks = {name: Tokenizer.from_file(str(path)) for name, path in paths.items()}
    toks["candidate"].encode_special_tokens = True
    totals = {name: {"tokens": 0, "bytes": 0, "seconds": 0.0, "roundtrip_failures": 0,
                     "unknown_ids": 0} for name in toks}
    rows = 0
    def rows_from_input():
        if args.panel_json:
            if args.role != "PANEL":
                raise ValueError("panel JSON must use PANEL role")
            document = json.loads(args.panel_json.read_text(encoding="utf-8"))
            for row in document["prompts"]:
                text = row["text"]
                yield {"role": "PANEL", "text": text, "sha256": hashlib.sha256(text.encode()).hexdigest()}
        elif args.legacy_validation:
            if args.role != "DEV":
                raise ValueError("historical selection diagnostics require DEV role")
            import numpy as np
            root = args.legacy_validation
            manifest_path = root / "export_manifest.json"
            from legacy_pool import EXPORT_SHA, TOKENIZER_SHA
            if file_sha(manifest_path) != EXPORT_SHA or file_sha(root / "tokenizer.json") != TOKENIZER_SHA:
                raise ValueError("unexpected legacy export")
            manifest = json.loads(manifest_path.read_text())
            names = ("val.bin", "val.doc_spans.start.npy", "val.doc_spans.length.npy")
            for name in names:
                if file_sha(root / name) != manifest["output_file_sha256"][name]["sha256"]:
                    raise ValueError("historical selection input hash mismatch")
            data = np.memmap(root / "val.bin", mode="r", dtype="<u2")
            starts = np.load(root / names[1], allow_pickle=False)
            lengths = np.load(root / names[2], allow_pickle=False)
            if len(starts) != manifest["validation"]["documents"] or len(lengths) != len(starts):
                raise ValueError("historical document count mismatch")
            old = Tokenizer.from_file(str(root / "tokenizer.json"))
            for start, length in zip(starts, lengths):
                ids = data[int(start):int(start + length)].tolist()
                if not ids or ids[-1] != 0 or 0 in ids[:-1]:
                    raise ValueError("historical selection boundary mismatch")
                text = old.decode(ids[:-1], skip_special_tokens=False)
                if old.encode(text, add_special_tokens=False).ids != ids[:-1]:
                    raise ValueError("historical selection roundtrip failed")
                yield {"role": "DEV", "text": text, "sha256": hashlib.sha256(text.encode()).hexdigest()}
        else:
            with args.input.open(encoding="utf-8") as stream:
                for line in stream:
                    yield json.loads(line)
    for row in rows_from_input():
        if row.get("role") != args.role or args.role not in ("DEV", "EVAL", "PANEL"):
            raise ValueError("wrong or unsupported role")
        text = row["text"]
        raw = text.encode("utf-8", "strict")
        if hashlib.sha256(raw).hexdigest() != row.get("sha256"):
            raise ValueError("input text hash mismatch")
        rows += 1
        for name, tok in toks.items():
            # Held-out fertility is DEV only; EVAL/PANEL test candidate roundtrip only.
            if args.role != "DEV" and name != "candidate":
                continue
            start = time.perf_counter()
            ids = tok.encode(text, add_special_tokens=False).ids
            elapsed = time.perf_counter() - start
            entry = totals[name]
            entry["seconds"] += elapsed
            entry["tokens"] += len(ids)
            entry["bytes"] += len(raw)
            entry["roundtrip_failures"] += tok.decode(ids, skip_special_tokens=False) != text
            unk = getattr(tok.model, "unk_token", None)
            unk_id = tok.token_to_id(unk) if unk is not None else None
            entry["unknown_ids"] += sum(x == unk_id for x in ids) if unk_id is not None else 0
    if not rows:
        raise ValueError("empty evaluation input")
    for entry in totals.values():
        n, b, seconds = entry["tokens"], entry["bytes"], entry["seconds"]
        entry["tokens_per_byte"] = n / b if b else None
        entry["tokens_per_second"] = n / seconds if seconds else None
        entry["projected_3b_hours"] = 3e9 * seconds / n / 3600 if n else None
    source = args.input or args.panel_json or args.legacy_validation / "export_manifest.json"
    result = {"evidence": "HOST; encode only; extrapolation excludes I/O and packing", "role": args.role,
              "input_warning": "Historical selection diagnostics, NOT the admitted SCO-873 DEV" if args.legacy_validation else None,
              "documents": rows, "input_sha256": file_sha(source),
              "tokenizer_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()},
              "results": totals}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    if totals["candidate"]["roundtrip_failures"] or totals["candidate"]["unknown_ids"]:
        raise SystemExit("candidate failed round-trip or unknown-ID check")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", type=Path)
    inputs.add_argument("--panel-json", type=Path)
    inputs.add_argument("--legacy-validation", type=Path)
    p.add_argument("--role", required=True, choices=("DEV", "EVAL", "PANEL"))
    p.add_argument("--tokenizer", required=True, type=Path)
    p.add_argument("--baseline", action="append", default=[], metavar="NAME=PATH")
    p.add_argument("--output", required=True, type=Path)
    main(p.parse_args())
