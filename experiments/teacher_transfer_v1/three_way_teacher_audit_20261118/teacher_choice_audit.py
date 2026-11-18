"""Audit two saved judge files against the exact same 3-teacher packet.

No inference, credentials, endpoint calls or retained answer text in output.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path

TEACHERS = ("lfm3", "ling", "nemotron")
MATCHUPS = set(combinations(TEACHERS, 2))
SOURCES = (
    "teacher_cache_lfm3_200_20261116/items.jsonl",
    "teacher_cache_ling_vs_nemotron_200_20261116/ling_items.jsonl",
    "teacher_cache_ling_vs_nemotron_200_20261116/nemotron_items.jsonl",
)
JUDGES = (
    ("verdicts.jsonl", "deepseek"),
    ("verdicts_qwen27b.jsonl", "Qwen3.8-27B-UD-Q4_K_XL"),
)
FLAGS = ("fluent", "on_topic", "clean_end")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path, digests, label):
    data = path.read_bytes()
    digests[label] = hashlib.sha256(data).hexdigest()
    rows = {}
    for line in data.splitlines():
        row = json.loads(line)
        key = row["id"]
        require(type(key) is str and bool(key) and key not in rows, "invalid or duplicate row ID")
        rows[key] = row
    require(bool(rows), "empty source")
    return rows


def bind_packet(packet, key, raw):
    require(packet.keys() == key.keys(), "key/packet IDs differ")
    sets = defaultdict(set)
    metadata = {}
    for row_id, row in packet.items():
        k = key[row_id]
        pid = row["prompt_id"]
        pair = tuple(sorted((k["A"], k["B"])))
        require(k["prompt_id"] == pid and pair in MATCHUPS and pair not in sets[pid],
                "key does not contain one copy of each expected pair")
        sets[pid].add(pair)
        m = tuple(row[f] for f in ("question", "context", "reference"))
        require(metadata.setdefault(pid, m) == m, "question/reference inconsistent within prompt")
        for side in ("A", "B"):
            source = raw[k[side]].get(pid)
            require(source is not None and source["answer"].strip() and
                    row["answer_" + side] == source["answer"].strip(), "answer not bound to source")
            require(source["prompt"] == raw["nemotron"][pid]["prompt"], "source prompt mismatch")
        require(raw["nemotron"][pid]["prompt"] == row["question"], "packet question mismatch")
    require(sets.keys() == set.intersection(*(set(x) for x in raw.values())) and
            all(s == MATCHUPS for s in sets.values()), "not an exact complete intersection")
    return sets


def validate_verdicts(verdict, key, judge):
    require(verdict.keys() <= key.keys(), "unknown verdict row")
    for v in verdict.values():
        require(v["judge_model"] == judge and v["winner"] in ("A", "B", "tie") and
                all(type(v[f"{s}_{f}"]) is bool for s in "ab" for f in FLAGS),
                "invalid judge, winner or rubric Boolean")


def metric(verdict, key, ids):
    by_pair = defaultdict(lambda: defaultdict(Counter))
    raw_winners = Counter()
    flags = defaultdict(Counter)
    for i in ids:
        k, v = key[i], verdict[i]
        pair = tuple(sorted((k["A"], k["B"])))
        position = "A" if k["A"] == pair[0] else "B"
        winner = v["winner"]
        raw_winners[winner] += 1
        by_pair[pair][position][k.get(winner, winner)] += 1
        for side in "AB":
            t = k[side]
            flags[t]["appearances"] += 1
            for f in FLAGS:
                flags[t][f] += int(v[f"{side.lower()}_{f}"])
    table = {}
    for pair, buckets in sorted(by_pair.items()):
        x, y = pair
        margins = [100 * (b[x] - b[y]) / b.total() for b in buckets.values()]
        table[" vs ".join(pair)] = {
            "first_teacher_in_A": dict(buckets["A"]),
            "first_teacher_in_B": dict(buckets["B"]),
            "wins_plus_losses_plus_ties": dict(buckets["A"] + buckets["B"]),
            "side_balanced_first_teacher_minus_second_pp": (
                sum(margins) / 2 if len(margins) == 2 else None),
        }
    return dict(winner_side=dict(raw_winners), matchups=table,
                flags_true_by_teacher={t: dict(c) for t, c in flags.items()})


def run(packet_dir, vault):
    digests = {}
    raw = {t: load(vault / source, digests, "source:" + t) for t, source in zip(TEACHERS, SOURCES)}
    packet, key = [load(packet_dir / f, digests, f) for f in ("pairs.jsonl", "key.jsonl")]
    clusters = bind_packet(packet, key, raw)
    verdicts = {}
    for file, judge in JUDGES:
        v = load(packet_dir / file, digests, file)
        validate_verdicts(v, key, judge)
        verdicts[judge] = v
    x, y = verdicts.values()
    ids = sorted(x.keys() & y.keys())
    ref = [i for i in ids if packet[i]["reference"] is not None]
    require(bool(ids) and bool(ref), "missing matched or reference verdict rows")
    return dict(
        evidence="SOURCE_BOUND_RETAINED_MODEL_JUDGES_RUBRIC_EXCLUDES_FACTUAL_ACCURACY",
        sha256=digests, teacher_source_rows={t: len(rows) for t, rows in raw.items()},
        common_source_prompts=len(clusters), total_pairs=len(packet),
        verdict_rows={j: len(v) for j, v in verdicts.items()},
        both_judges_rows=len(ids),
        both_judges_complete_triplet_prompts=sum(n == 3 for n in Counter(
            key[i]["prompt_id"] for i in ids).values()),
        identical_verdict_winner_including_tie=sum(x[i]["winner"] == y[i]["winner"] for i in ids),
        shared_reference_pairs=len(ref),
        all_shared={j: metric(v, key, ids) for j, v in verdicts.items()},
        reference_only={j: metric(v, key, ref) for j, v in verdicts.items()},
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--packet", required=True, type=Path)
    ap.add_argument("--vault", required=True, type=Path)
    a = ap.parse_args()
    print(json.dumps(run(a.packet, a.vault), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
