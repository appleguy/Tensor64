"""Review one fixed question-placement experiment. Reads original score streams.

Supply four 64-line JSONL panels in last/0, last/1, first/0, first/1 order.
Supply eight JSONL score objects, in the same order for each native export,
question-last training first. The dense reference is optional. For binding add
the four question-last results (grouped then crossed, orders 0 and 1). No model calls.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from weight_review import blinded, final, labels, paired_pvalue

EXPORTS = {
    "last": "38fa684a7b82825820ca2c810541bc503b8bbd8d4a76fe8395d68f934bb41df9",
    "first": "83209c1332241c3a46f316f05711cdead234fd145935e090836115027f7015d3",
}
BINDING = {
    "grouped": "c4cbf671f43b41a30aa06000260dfcc02e8252c23e832594b3969c362dac3e43",
    "crossed": "a5e217bca113879d58ac9ad15740a4bab0315c39d2955ef3f18643f81c168f7b",
}
PANELS = {
    ("last", 0): "117021de83aad81de25541be78a7ceff9be069dee9c0b074a19d525963723c31",
    ("last", 1): "cc4b9aacbf57b3ae6bbfe590b3c2cea15ab1232cb8535b25f67f13f59a6b4cf1",
    ("first", 0): "b3ad9f28531fb7f7b033d80371212ff09902bf757cca32f4911f53e93462a550",
    ("first", 1): "592ec974623be1142534004a80af1228130981036d5ea7f2436ad20d7bc882b2",
}


def read_native(panels, scores, *, binding=False):
    rows = {}
    exports = BINDING if binding else EXPORTS
    streams = list(PANELS.items())[:2 if binding else 4]
    if len(panels) != 256 or len(scores) != len(exports) * len(streams):
        raise ValueError("Incomplete comparison")
    for n, (train, export) in enumerate(exports.items()):
        for j, ((test, order), pin) in enumerate(streams):
            src = panels[j * 64:(j + 1) * 64]
            d = scores[n * len(streams) + j]
            if (d["export_sha256"] != export or d["panel_sha256"] != pin
                    or d["cap"] != 40 or d["precision"] != "bf16" or d["step"] != 128):
                raise ValueError("Mismatched score identity")
            for i, (q, r) in enumerate(zip(src, d["records"], strict=True)):
                coords = (q["context"], q["subject"], q["swap"])
                if coords != (i // 4, i // 2 % 2, i % 2) or any(r[k] != v for k, v in q.items()):
                    raise ValueError("Mismatched prompt, assignment or label")
                k = f"{q['id']}-{order}"
                row = rows.setdefault(k, dict(q, order=order, prompts={}, arms={}))
                if any(q[f] != row[f] for f in q if f != "prompt"):
                    raise ValueError("Only placement may change")
                row["prompts"][test] = q["prompt"]
                count = r["length"]
                if (not 0 < count <= 40 or r["prompt_tokens"] + 40 > 128
                        or count != len(r["tokens"]) + int(r["stop"] is not None)
                        or (r["stop"] is None and count < 40)):
                    raise ValueError("Invalid generation length")
                row["arms"][train + "_" + test] = dict(
                    stop=r["stop"] is not None and count < 40, text=r["text"],
                    prompt=r["prompt_tokens"], generated=count)
    if len(rows) != 128 or any(len(r["arms"]) != len(streams) for r in rows.values()):
        raise ValueError("Missing or duplicate item")
    return rows


def norm(s):
    return " ".join(s.casefold().split()).removesuffix(".")


def obvious(rows):
    """Only exact bare keys pass automatically. Recheck all possible aliases in context."""
    lookup = {}
    for k, stopped, text in ((k, a["stop"], final(a))
                             for k, r in rows.items() for a in r["arms"].values()):
        row = rows[k]
        if not stopped or norm(text) in {"", "unknown", norm(row["foil"])}:
            lookup[k, stopped, text] = False
        elif norm(text) == norm(row["answer"]):
            lookup[k, stopped, text] = True
    return lookup


def blind_sheet(rows, known):
    for k, letter, _, text, _ in blinded(rows, known):
        if letter == "A":
            r = rows[k]
            print(k, json.dumps(r["prompt"], ensure_ascii=False), r["answer"], r["foil"], sep="\t")
        print(letter, json.dumps(text, ensure_ascii=False), sep="\t")


def add_dense(rows, raw):
    from visitor_review import dense

    ids = {f"{test}-{r['order']}-{r['id']}": (k, test)
           for k, r in rows.items() for test in ("last", "first")}
    prompts = {key: rows[k]["prompts"][test].removeprefix("Question: ").removesuffix("\nAnswer:")
               for key, (k, test) in ids.items()}
    parsed = dense(raw, prompts, max_new=40)
    if set(parsed) != set(ids):
        raise ValueError("Incomplete dense panel")
    for key, (k, test) in ids.items():
        item = parsed[key]
        if item["generated"] >= 40:
            item["stop"] = False
        rows[k]["arms"]["dense_" + test] = item


def measure(rows, decisions, contrasts_to_score=None):
    """Group repeated questions by situation, never by generation slot."""
    stats, wins, complete, contrasts = {}, {}, {}, {}
    for model in next(iter(rows.values()))["arms"]:
        answers = {k: r["arms"][model] for k, r in rows.items()}
        good = {k for k, a in answers.items() if decisions[k, a["stop"], final(a)]}
        wins[model] = good
        correct = Counter((rows[k]["context"], rows[k]["subject"]) for k in good)
        questions = sorted([c, q] for (c, q), n in correct.items() if n == 4)
        bases = sorted(c for c, n in Counter(c for c, _ in questions).items() if n == 2)
        complete[model] = set(bases)
        groups, totals = {}, Counter(caps=0, unknown=0, both_values=0, neither_value=0)
        for k, r in rows.items():
            a = answers[k]
            text = norm(final(a))
            totals["prompt"] += a["prompt"]
            totals["generated"] += a["generated"]
            if not a["stop"]:
                totals["caps"] += 1
                continue
            if text == "unknown":
                totals["unknown"] += 1
            value, foil = norm(r["answer"]), norm(r["foil"])
            has_gold, has_foil = [bool(re.search(r"(?<!\w)" + re.escape(s) + r"(?!\w)", text))
                                  for s in (value, foil)]
            if has_gold != has_foil:
                chosen = value if has_gold else foil
                totals["gold_only" if has_gold else "foil_only"] += 1
                key = (r["context"], r["swap"], r["order"])
                groups.setdefault(key, []).append(chosen)
                totals["first_value" if has_gold == (r["subject"] == r["order"])
                       else "last_value"] += 1
            else:
                totals["both_values" if has_gold else "neither_value"] += 1
            totals["exact"] += text == value
        stats[model] = dict(totals, useful=len(good), questions=len(questions), bases=len(bases),
                            question_ids=questions, base_ids=bases,
                            repeated=sum(len(v) == 2 and v[0] == v[1] for v in groups.values()),
                            correct_by_kind=dict(Counter(rows[k]["kind"] for k in good)))
        kinds = {r["context"]: r["kind"] for r in rows.values()}
        stats[model]["questions_by_kind"] = dict(Counter(kinds[c] for c, _ in questions))
        stats[model]["bases_by_kind"] = dict(Counter(kinds[c] for c in bases))
    contexts = sorted({r["context"] for r in rows.values()})

    def changes(model, control):
        gains = wins[model] - wins[control]
        losses = wins[control] - wins[model]
        ds = Counter(rows[k]["context"] for k in gains)
        ds.subtract(rows[k]["context"] for k in losses)
        contrasts[model + "_vs_" + control] = dict(
            gains=sorted(gains), losses=sorted(losses),
            base_gains=sorted(complete[model]-complete[control]),
            base_losses=sorted(complete[control]-complete[model]),
            paired_p=paired_pvalue([ds[c] for c in contexts]))

    if contrasts_to_score is None:
        contrasts_to_score = [
            ("first_last", "last_last"), ("last_first", "last_last"),
            ("first_first", "last_first"), ("first_first", "first_last"),
        ]
        if "dense_first" in stats:
            contrasts_to_score.append(("dense_first", "dense_last"))
        if "grouped_last" in stats:
            contrasts_to_score.extend([("grouped_last", "last_last"),
                                       ("crossed_last", "grouped_last"),
                                       ("crossed_last", "last_last")])
    for model, control in contrasts_to_score:
        changes(model, control)
    return {"stats": stats, "contrasts": contrasts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--panels", type=Path, required=True)
    parser.add_argument("--native-grades", type=Path)
    parser.add_argument("--dense", type=Path)
    parser.add_argument("--dense-grades", type=Path)
    parser.add_argument("--binding", type=Path)
    parser.add_argument("--binding-grades", type=Path)
    args = parser.parse_args()

    def read(p):
        return [json.loads(line) for line in p.read_text().splitlines()]
    if args.binding and not args.dense_grades:
        parser.error("Reuse both frozen reviews before adding binding")
    if args.binding_grades and not args.binding:
        parser.error("--binding-grades requires --binding")
    panels = read(args.panels)
    rows = read_native(panels, read(args.native))
    known = obvious(rows)
    if not args.native_grades:
        if args.dense or args.dense_grades:
            parser.error("Grade native responses first")
        return blind_sheet(rows, known)
    known.update(labels(rows, json.loads(args.native_grades.read_bytes()), known))
    if args.dense:
        add_dense(rows, json.loads(args.dense.read_bytes()))
        known.update(obvious(rows))
        if not args.dense_grades:
            return blind_sheet(rows, known)
        known.update(labels(rows, json.loads(args.dense_grades.read_bytes()), known))
    elif args.dense_grades:
        parser.error("--dense-grades requires --dense")
    if args.binding:
        extra = read_native(panels, read(args.binding), binding=True)
        for k, r in extra.items():
            rows[k]["arms"].update(r["arms"])
        known.update(obvious(rows))
        if not args.binding_grades:
            return blind_sheet(rows, known)
        known.update(labels(rows, json.loads(args.binding_grades.read_bytes()), known))
    print(json.dumps(measure(rows, known), indent=2))


if __name__ == "__main__":
    main()

# tensor64-training-lead · Codex GPT-6 · 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-dlq.12.53.1
