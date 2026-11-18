"""Replay retained D640 instruction-CE data geometry without importing Torch."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import unicodedata

from experiments.g2b_sft_design.templates import EOS, IGNORE, chat, load_tokenizer

RECORDS = "b4e14d3a324e2b50fefefce467a3cd42c9fa2b861baff054ca92ad77d4149c8c"
TOKENIZER = "27ac228a3eb01c8935f70d715d4c0550a16afb563325157b7bf3e5742919c611"
SEQ = 512
BATCH = 4


def pinned(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"input SHA mismatch: {path.name}")
    return data


def visible(text):
    return any(not c.isspace() and not unicodedata.category(c).startswith("C") for c in text)


def packed_counts(labels, seq=SEQ):
    windows = [
        (len(group), sum(group), group.count(2))
        for i in range(0, len(labels), seq)
        if (group := labels[i:i + seq]) and any(group)
    ]
    # 1 denotes a non-EOS supervised position; 2 an EOS label.
    return {
        "windows": len(windows),
        "nonpadding_positions": sum(w[0] for w in windows),
        "labels": sum(w[1] - w[2] for w in windows),
        "eos_labels": sum(w[2] for w in windows),
        "full_updates_per_epoch": len(windows) // BATCH,
    }


def replay(rows, tok):
    masks = {"train": bytearray(), "val": bytearray()}
    source_counts = {key: Counter() for key in masks}
    empty_users = Counter()
    incomplete = Counter()
    dropped = 0
    for row in rows:
        if row.get("accepted_for_training") is False:
            dropped += 1
            continue
        doc, source, turns = row["record_id"], row["source_family"], row["turns"]
        group = row.get("pair_id") or doc
        if not all(isinstance(v, str) and v.strip() for v in (doc, group, source)):
            raise ValueError("missing record, group or source family")
        dst = "val" if int(hashlib.sha256(group.encode()).hexdigest(), 16) % 1000 < 50 else "train"
        users = [text for role, text in turns if role == "user"]
        _, y = chat(tok, turns)  # seq-packed trainer does not trim complete records
        if not users or not all(visible(u) for u in users):
            empty_users[dst] += 1
        if row.get("completion_finished") is False:
            y[-1] = IGNORE
            incomplete[dst] += 1
        source_counts[dst][source] += 1
        masks[dst].extend(0 if t == IGNORE else 2 if t == EOS else 1 for t in y)
        masks[dst].append(0)  # explicitly unsupervised packed separator
    return {
        "excluded_by_record_flag": dropped,
        "splits": {
            dst: {
                **packed_counts(mask),
                "records": sum(source_counts[dst].values()),
                "record_sources": dict(sorted(source_counts[dst].items())),
                "records_with_empty_user": empty_users[dst],
                "records_with_masked_final_eos": incomplete[dst],
            }
            for dst, mask in masks.items()
        },
    }


def audit(records, tokenizer):
    raw = pinned(records, RECORDS)
    pinned(tokenizer, TOKENIZER)
    report = replay((json.loads(row) for row in raw.splitlines() if row.strip()), load_tokenizer(tokenizer))
    train, val = report["splits"]["train"], report["splits"]["val"]
    if (train["records"] + val["records"], train["windows"], val["windows"],
        train["labels"], 2 * train["full_updates_per_epoch"]) != (45929, 13992, 698, 4997712, 6996):
        raise ValueError("record copy/dialect does not reconstruct retained run geometry")
    return {
        **report, "input_sha256": {"records": RECORDS, "tokenizer": TOKENIZER},
        "scope": "retained matched lr3e-5 sibling record stream; instruction masks, no model or rights clearance",
        "training_authorized": False,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("records", type=Path)
    p.add_argument("tokenizer", type=Path)
    a = p.parse_args()
    print(json.dumps(audit(a.records, a.tokenizer), indent=2, sort_keys=True))
