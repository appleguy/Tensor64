"""Report what the LFM3 scoring log and one cache directory actually contain.

This is a filename and size inventory, not payload validation or KD admission.
"""
import argparse
import hashlib
import json
import re
import stat
from pathlib import Path

PAYLOAD = re.compile(r"([\w-]+)\.top32\.(bin|jsonl)(\.part)?", re.ASCII)


def inventory(root: Path) -> dict:
    raw = (root / "rates.tsv").read_bytes()
    rates = {}
    for line_num, line in enumerate(raw.decode().splitlines(), 1):
        fields = line.split("\t")
        if len(fields) != 6 or not re.fullmatch(r"[\w-]+", fields[0], re.ASCII):
            raise ValueError(f"malformed rates.tsv line {line_num}")
        name, docs, rows, *_ = fields
        if name in rates:
            raise ValueError(f"duplicate rate entry: {name}")
        docs, rows = int(docs), int(rows)
        if min(docs, rows) <= 0:
            raise ValueError(f"nonpositive counts: {name}")
        rates[name] = {"logged_docs": docs, "logged_native_rows": rows}

    final, partial = {}, {}
    for path in sorted(root.iterdir()):
        m = PAYLOAD.fullmatch(path.name)
        if not m:
            continue
        name, fmt, part = m.groups()
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"not a regular payload file: {path.name}")
        if part:
            partial[path.name] = info.st_size
        else:
            if name in final:
                raise ValueError(f"multiple final payload formats: {name}")
            final[name] = {"format": fmt, "bytes": info.st_size}

    groups = {"rate_and_nonempty_final": {}, "rate_only": {},
              "nonempty_final_only": {}, "empty_final": {}, "partial": partial}
    for name in sorted(rates.keys() | final.keys()):
        rate = rates.get(name, {})
        payload = final.get(name, {})
        if payload.get("bytes", 0):
            key = "rate_and_nonempty_final" if rate else "nonempty_final_only"
        elif payload:
            key = "empty_final"
        else:
            key = "rate_only"
        groups[key][name] = rate | payload

    return {"scope": "single-directory filename and size inventory; not KD admission",
            "rates_sha256": hashlib.sha256(raw).hexdigest(),
            "rate_entries": len(rates),
            "group_counts": {key: len(entries) for key, entries in groups.items()},
            "groups": groups}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache_dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(inventory(args.cache_dir), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
