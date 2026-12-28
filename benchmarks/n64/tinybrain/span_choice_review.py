"""Read fixed-key likelihoods. These scores never count as generated answers."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import median

from attention_review import PINS, placement_changes, questions, relocate


def summarize(rows, scores):
    """Pair by passage, then by question with the correct value swapped."""
    if len(scores) != len(rows) or {v["id"] for v in scores} != rows.keys():
        raise ValueError("Missing or duplicated score")
    passage, swapped, by_question, by_base = (defaultdict(dict) for _ in range(4))
    margins = {"far": [], "near": []}
    for score in scores:
        row = rows[score["id"]]
        base, who = row["qid"]
        swap, order, position = row["assignment"], row["order"], row["location"]
        margin = score["own"] - score["competing"]
        if not math.isfinite(margin) or position != score["position"]:
            raise ValueError("Bad score or evidence location")
        margins[position].append(margin)
        passage[base, swap, order][position] = margin
        swapped[base, who, order][swap] = margin
        by_question[base, who][swap, order] = margin
        by_base[base][who, swap, order] = margin
    for group, expected in ((passage, 2), (swapped, 2), (by_question, 4), (by_base, 8)):
        if any(len(g) != expected for g in group.values()):
            raise ValueError("Incomplete assignment group")

    def right(group):
        return sum(min(g.values()) > 0 for g in group.values())

    def movement(group):
        # In either kind of pair each candidate occurs once with each sign.
        # A positive sum can indicate sensitivity even when a fixed prior wins.
        return sum(sum(g.values()) > 0 for g in group.values())

    keys = defaultdict(set)
    preferred = defaultdict(set)
    for row in rows.values():
        keys[row["qid"][0]].add(row["answer"])
    if any(len(v) != 2 for v in keys.values()):
        raise ValueError("Expected exactly two keys per situation")
    for score in scores:
        row = rows[score["id"]]
        base, answer = row["qid"][0], row["answer"]
        if score["own"] == score["competing"]:
            preferred[base].update(keys[base])
        elif score["own"] > score["competing"]:
            preferred[base].add(answer)
        else:
            preferred[base].update(keys[base] - {answer})

    return dict(near=sum(x > 0 for x in margins["near"]), far=sum(x > 0 for x in margins["far"]),
                ties=sum(x == 0 for v in margins.values() for x in v),
                median_near=median(margins["near"]), median_far=median(margins["far"]),
                same_near=sum(p["near"] > 0 > p["far"] for p in passage.values()),
                same_far=sum(p["far"] > 0 > p["near"] for p in passage.values()),
                reversed=sum(max(p.values()) < 0 for p in passage.values()),
                same_key_all_eight=sum(len(v) == 1 for v in preferred.values()),
                both_questions=right(passage), both_assignments=right(swapped),
                question_shift=movement(passage), assignment_shift=movement(swapped),
                complete_questions=right(by_question), complete_situations=right(by_base))


def compare_placement(rows, original, moved, *, public=False, remove=False):
    """Two files from the same model, changing only where the filler is placed."""
    fields = ("export_sha256", "tokenizer_sha256", "precision", "step", "manifest_sha256")
    panels = ("front", "short") if remove else ("span", "front")
    for panel, data in zip(panels, (original, moved)):
        if (data["panel_sha256"] != PINS[panel][0] or data["scored"] != len(rows)
                or data["continuations"] != 2 * len(rows)):
            raise ValueError("Wrong placement or incomplete continuation set")
        if public and set(data) != {"panel_sha256", "scored", "continuations", "records"}:
            raise ValueError("Expected public KLM choice records")
        if not public and (data.get("attention_window") != "mixed96" or any(not data.get(k) for k in fields)):
            raise ValueError("Native relocation must preserve the mixed window")
    if any(original.get(k) != moved.get(k) for k in fields):
        raise ValueError("Checkpoint changed during relocation")
    labels = {"earlier": "far", "later": "near"}
    def ordered(items):
        if any(r["position"] not in labels for r in items):
            raise ValueError("Expected earlier/later in the relocated file")
        return [dict(r, position=labels[r["position"]]) for r in items]
    source = ordered(original["records"]) if remove else original["records"]
    target = ordered(moved["records"])
    def outcomes(records):
        return {r["id"]: r["own"] > r["competing"] for r in records}
    def describe(records):
        return {k.replace("far", "earlier").replace("near", "later"): v
                for k, v in summarize(rows, records).items()}
    return {("front" if remove else "original"): describe(source), panels[1]: describe(target),
            "placement": placement_changes(rows, outcomes(source), outcomes(target))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prompts", type=Path)
    p.add_argument("mixed", type=Path)
    p.add_argument("full", type=Path, help="Full mask scores, or relocated scores with --front-panel")
    p.add_argument("--front-panel", type=Path, help="Compare two filler placements using the same mask")
    p.add_argument("--short-panel", type=Path, help="Compare front vs no paragraph, in that order")
    p.add_argument("--public", action="store_true", help="Public KLM placement files with separate model metadata")
    args = p.parse_args()
    rows = questions("span", [args.prompts])
    if args.front_panel:
        relocate(rows, questions("front", [args.front_panel]))
        if args.short_panel:
            relocate(rows, questions("short", [args.short_panel]), remove=True)
        result = compare_placement(rows, json.loads(args.mixed.read_bytes()), json.loads(args.full.read_bytes()),
                                   public=args.public, remove=bool(args.short_panel))
        print(json.dumps(result, indent=2))
        return
    if args.public or args.short_panel:
        p.error("--public and --short-panel require --front-panel")
    result = {}
    previous = None
    for mode, name in (("mixed96", args.mixed), ("full", args.full)):
        d = json.loads(name.read_bytes())
        pin = tuple(d[k] for k in ("export_sha256", "tokenizer_sha256", "precision", "step", "manifest_sha256"))
        if (d["panel_sha256"] != PINS["span"][0] or d["attention_window"] != mode or
                d["scored"] != 128 or d["continuations"] != 256 or previous not in (None, pin)):
            raise ValueError("Expected the same checkpoint on both masks")
        previous = pin
        result[mode] = summarize(rows, d["records"])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

