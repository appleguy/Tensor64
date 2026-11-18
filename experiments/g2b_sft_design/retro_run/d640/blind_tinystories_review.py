"""Pair identical raw-story prompts without disclosing arm; summarize paired ratings."""
import argparse
from collections import Counter
import hashlib
import hmac
import json
from pathlib import Path
import random
import secrets
import statistics

CRITERIA = ("continues_prompt", "consistent", "no_distracting_repetition", "complete_ending")
STOPS = {"eos", "cap", "unexpected_control"}


def index(rows):
    out = {r["id"]: r for r in rows}
    if len(out) != len(rows) or not out:
        raise ValueError("empty or duplicate IDs")
    return out


def blind(parent, continued, panel, secret):
    old, new, expected = map(index, (parent, continued, panel))
    if old.keys() != new.keys() or old.keys() != expected.keys():
        raise ValueError("panel and arms do not cover the same IDs")
    rows, keys = [], []
    for rid in sorted(expected):
        a, b, prompt = old[rid], new[rid], expected[rid]["prompt"]
        if a["prompt"] != prompt or b["prompt"] != prompt:
            raise ValueError("prompt mismatch")
        if any(item["stop"] not in STOPS or not isinstance(item["text"], str) for item in (a, b)):
            raise ValueError("malformed generated row")
        swap = hmac.digest(secret, b"side:" + rid.encode(), "sha256")[0] & 1
        pair_id = hmac.digest(secret, b"id:" + rid.encode(), "sha256").hex()[:24]
        left, right = (b, a) if swap else (a, b)
        rows.append(dict(id=pair_id, prompt=prompt, A=left["text"], B=right["text"]))
        keys.append(dict(id=pair_id, original_id=rid, continued_side="A" if swap else "B",
                         stop_parent=a["stop"], stop_continued=b["stop"]))
    rows.sort(key=lambda r: r["id"])
    return rows, keys


def summarize(key, review, *, criteria=CRITERIA, joint="all_four"):
    keys, ratings = map(index, (key, review))
    if keys.keys() != ratings.keys():
        raise ValueError("review must include exactly the frozen IDs")
    series = {c: [] for c in (*criteria, joint)}
    flags = {s: Counter() for s in ("parent", "continued")}
    for rid in sorted(keys):
        k, r = keys[rid], ratings[rid]
        if k["continued_side"] not in ("A", "B"):
            raise ValueError("invalid side")
        for side in ("A", "B"):
            if set(r[side]) != set(criteria) or any(type(v) is not bool for v in r[side].values()):
                raise ValueError("each criterion needs a Boolean rating")
        a, b = (r["B"], r["A"]) if k["continued_side"] == "A" else (r["A"], r["B"])
        for c in criteria:
            series[c].append((a[c], b[c]))
        series[joint].append((all(a.values()), all(b.values())))
        for arm in flags:
            stop = k["stop_" + arm]
            if stop not in STOPS:
                raise ValueError("invalid stop")
            flags[arm][stop] += 1
    stats = {}
    rng = random.Random(64044)
    n = len(keys)
    for c, vals in series.items():
        diff = [int(after) - int(before) for before, after in vals]
        boot = sorted(statistics.mean(rng.choices(diff, k=n)) for _ in range(4000))
        stats[c] = dict(parent=sum(x for x, _ in vals), continued=sum(y for _, y in vals),
                        improved_pairs=diff.count(1), regressed_pairs=diff.count(-1),
                        delta=statistics.mean(diff), paired_percentile_95=[boot[100], boot[3899]])
    return dict(pairs=n, criteria=stats, stop_counts=flags,
                interval_note="Paired item bootstrap; descriptive on this small development panel only.")


def read(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]


def write_jsonl(path, rows, mode):
    path.touch(mode=mode, exist_ok=False)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    make = sub.add_parser("blind")
    for x in ("parent", "continued", "panel", "questions", "private_key"):
        make.add_argument(x, type=Path)
    score = sub.add_parser("score")
    score.add_argument("private_key", type=Path)
    score.add_argument("ratings", type=Path)
    a = p.parse_args()
    if a.mode == "blind":
        rows, keys = blind(read(a.parent), read(a.continued), read(a.panel), secrets.token_bytes(32))
        write_jsonl(a.private_key, keys, 0o600)
        write_jsonl(a.questions, rows, 0o600)
    else:
        print(json.dumps(summarize(read(a.private_key), read(a.ratings)), indent=2))


if __name__ == "__main__":
    main()
