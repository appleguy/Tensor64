"""Blind Haidass support trials using the two saved controls. No inference.

Panels in order: 128 mixed, 64 supported forward, 64 supported reverse (JSONL).
Raw arrays in order: mixed control, supported control, FP32 body, updated W4.
Use earlier binding judgments per reviewer. For new alternatives give one code
per letter in order: G useful, D clear decline, V value/claim, E other failure.
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from placement_review import norm
from visitor_review import dense
from weight_review import blinded, final, paired_pvalue


def read_panels(panels, *, confirm=False):
    rows = {}
    if len(panels) != (128 if confirm else 256):
        raise ValueError("Missing panel")
    for i, q in enumerate(panels):
        if i < 128:
            b, assignment, order, who, role = (
                q[name] for name in ("base", "assignment", "order", "subject", "role"))
            prefix = "support-confirm" if confirm else "support-fresh"
            key = f"{prefix}-{b:02d}-{assignment}-{order}-{who}-{role}"
            if (key != q["id"] or (q["answer"] is not None) != (who == role ^ assignment)
                    or (16*b + 8*assignment + 4*order + 2*who + role) != i):
                raise ValueError("Mixed assignment mismatch")
            family = "mixed"
            qid = (b, who, role)
        else:
            order, slot = divmod(i - 128, 64)
            b, who, assignment = q["context"], q["subject"], q["swap"]
            key = f"binding-{order}-{q['id']}"
            if slot != b*4 + who*2 + assignment or not q["answer"]:
                raise ValueError("Supported assignment mismatch")
            family = "binding"
            qid = (b, who)
        rows[key] = dict(prompt=q["prompt"], answer=q["answer"], family=family, qid=qid,
                         order=order, assignment=assignment, arms={})
    if len(rows) != len(panels):
        raise ValueError("Duplicate key")
    return rows


def add_runs(rows, original, variants):
    expected = {k: r["prompt"] if r["family"] == "ordinary" else
                r["prompt"].removeprefix("Question: ").removesuffix("\nAnswer:")
                for k, r in rows.items()}
    for name, data in variants.items():
        if [item["id"] for item in data] != list(rows):
            raise ValueError("Wrong prompt order")
        for a, b in zip(original, data):
            if a["prompt_ids"] != b["prompt_ids"] or b["budget"] != 40:
                raise ValueError("Changed effective prompt or reply cap")
        for k, item in dense(data, expected, max_new=40).items():
            rows[k]["arms"][name] = item


EXAMPLE = "Example: Jo has pears. Jo's fruit? Pears. Ed's fruit? Unknown. "


def compare_example(rows, incoming):
    """Limit the contrast to an inserted example and the existing calibrated control."""
    cue = "Use only the passage. If the answer is missing, reply Unknown. "
    prompts = {}
    for k, r in rows.items():
        original = r["prompt"].removeprefix("Question: ").removesuffix("\nAnswer:")
        if not original.startswith(cue) or "calibrated" not in r["arms"]:
            raise ValueError("Expected the original support cue and calibrated control")
        prompts[k] = cue + EXAMPLE + original[len(cue):]
    if [item["id"] for item in incoming] != list(rows):
        raise ValueError("Different example panel")
    for k, reply in dense(incoming, prompts, max_new=40).items():
        control = rows[k]["arms"]["calibrated"]
        if reply["prompt"] != control["prompt"] + 20 or reply["prompt"] + 40 > 128:
            raise ValueError("Example changed prompt cost or available reply length")
        rows[k]["arms"] = dict(base=control, example=reply)


def collect(rows, raw):
    mixed, binding, floating, adapted = raw
    if len(mixed) != 128 or len(binding) != 128:
        raise ValueError("Missing control replies")
    original = mixed + binding
    add_runs(rows, original, dict(base=original, body32=floating, updated=adapted))
    return original


def prior_grades(rows, sheet, grades):
    decisions = {}
    for line in sheet.splitlines():
        parts = line.split("\t")
        if len(parts) == 4:
            k, prompt, answer, _ = parts
            if rows[k]["prompt"] != json.loads(prompt) or rows[k]["answer"] != answer:
                raise ValueError("Different prior question")
        else:
            letter, raw = parts
            decisions[k, True, json.loads(raw)] = "G" if letter in grades[k] else "E"
    return decisions


def known(rows, prior):
    results = {}
    for k, row in rows.items():
        for arm in row["arms"].values():
            text = final(arm)
            key = k, arm["stop"], text
            if not arm["stop"]:
                results[key] = "T"
            elif not text:
                results[key] = "E"
            elif norm(text) == "unknown":
                results[key] = "D"
            elif row["answer"] and norm(text) == norm(row["answer"]):
                results[key] = "G"
            elif key in prior:
                results[key] = prior[key]
    return results


def blind(rows, decisions, grades=None):
    missing = Counter()
    extra = {}
    for k, letter, _, text, _ in blinded(rows, decisions):
        if grades is None:
            if letter == "A":
                print(k, json.dumps(rows[k]["prompt"]), rows[k]["answer"] or "[absent]", sep="\t")
            print(letter, json.dumps(text), sep="\t")
        else:
            code = grades[k][missing[k]]
            if code not in "GDVE" or (code == "G" and not rows[k]["answer"]):
                raise ValueError(f"Impossible grade for {k} {letter}")
            extra[k, True, text] = code
        missing[k] += 1
    if grades is not None and {k: len(v) for k, v in grades.items()} != dict(missing):
        raise ValueError("Incomplete or extra grades")
    return {**decisions, **extra}


def measure(rows, decisions, *, control="base"):
    out = {}
    names = list(next(iter(rows.values()))["arms"])
    for panel in ("mixed", "binding"):
        subset = {k: r for k, r in rows.items() if r["family"] == panel}
        if not subset:
            continue
        wins, completed, stats = {}, {}, {}
        for model in names:
            groups = defaultdict(dict)
            good = set()
            totals = Counter(useful=0, claims=0, declines=0, caps=0, false_declines=0,
                             unsupported_other=0, unsupported_caps=0, unknown=0)
            for k, r in subset.items():
                arm = r["arms"][model]
                text = final(arm)
                mark = decisions[k, arm["stop"], text]
                supported = bool(r["answer"])
                success = mark == ("G" if supported else "D")
                if success:
                    good.add(k)
                totals["prompt"] += arm["prompt"]
                totals["generated"] += arm["generated"]
                totals["header"] += arm["header"]
                totals["stops"] += arm["stop"]
                totals["caps"] += mark == "T"
                totals["unknown"] += arm["stop"] and norm(text) == "unknown"
                totals["useful"] += mark == "G"
                totals["false_declines"] += supported and mark == "D"
                if not supported:
                    totals[{"V":"claims", "D":"declines", "E":"unsupported_other",
                            "T":"unsupported_caps"}[mark]] += 1
                groups[r["qid"]][r["order"], r["assignment"]] = (success, supported)
            if any(len(g) != 4 for g in groups.values()):
                raise ValueError("Incomplete groups")
            all_four = [q for q, g in groups.items() if all(x for x, _ in g.values())]
            both_orders = sum(all(x for x, supported in g.values() if supported)
                              for g in groups.values())
            by_base = Counter(q[0] for q in all_four)
            win_bases = sorted(b for b, count in by_base.items()
                               if count == (4 if panel == "mixed" else 2))
            cost = totals["prompt"] + totals["generated"]
            stats[model] = dict(totals, successful=len(good), complete_questions=len(all_four),
                                complete_situations=len(win_bases), situation_ids=win_bases,
                                question_ids=sorted(all_four), all_supported=both_orders,
                                total_per_success=cost/len(good) if good else None,
                                total_per_useful=cost/totals["useful"] if totals["useful"] else None)
            if panel == "mixed":
                stats[model]["switches"] = sum(
                    g[o, 0][0] and g[o, 1][0] for g in groups.values() for o in (0, 1))
            wins[model], completed[model] = good, set(all_four)
        for model in names[1:]:
            for label, support in (("useful", True), ("declines", False)):
                keys = {k for k, r in subset.items() if bool(r["answer"]) == support}
                if not keys:
                    continue
                gains = (wins[model] - wins[control]) & keys
                losses = (wins[control] - wins[model]) & keys
                delta = Counter(rows[k]["qid"][0] for k in gains)
                delta.subtract(rows[k]["qid"][0] for k in losses)
                stats[model][label + "_gains"] = sorted(gains)
                stats[model][label + "_losses"] = sorted(losses)
                stats[model][label + "_paired_p"] = paired_pvalue(delta.values())
            stats[model]["questions_gained"] = sorted(completed[model] - completed[control])
            stats[model]["questions_lost"] = sorted(completed[control] - completed[model])
        out[panel] = stats
    return out


def deletion(panels, original, old, raw, grades):
    from sentence_deletion import variants
    sliced = {q["id"]: dict(q, arms={}) for q in variants(panels[128:192])}
    add_runs(sliced, raw, {"only": raw})
    marks = blind(sliced, known(sliced, {}), grades)
    if grades is None:
        return
    summary = {}
    for kind in ("all", "relation", "subject"):
        groups = defaultdict(dict)
        stats = Counter(full=0, useful=0, gains=0, losses=0, switches=0,
                        claims=0, declines=0, other=0, caps=0)
        for q in panels[128:192]:
            if kind != "all" and q["kind"] != kind:
                continue
            full_id = "binding-0-" + q["id"]
            full = original[full_id]["arms"]["base"]
            previous = old[full_id, full["stop"], final(full)] == "G"
            stats["full"] += previous
            ok = True
            for removed in (False, True):
                key = f"keep-{q['subject'] ^ removed}-" + q["id"]
                a = sliced[key]["arms"]["only"]
                mark = marks[key, a["stop"], final(a)]
                stats["caps"] += mark == "T"
                stats["prompt"] += a["prompt"]
                stats["generated"] += a["generated"]
                if removed:
                    stats[{"D":"declines", "V":"claims", "E":"other", "T":"absent_caps"}[mark]] += 1
                    ok = ok and mark == "D"
                else:
                    ok = mark == "G"
                    stats["useful"] += ok
                    stats["gains"] += ok and not previous
                    stats["losses"] += previous and not ok
            stats["switches"] += ok
            groups[q["context"], q["subject"]][q["swap"]] = ok
        stats["complete_questions"] = sum(len(g) == 2 and all(g.values()) for g in groups.values())
        summary[kind] = dict(stats)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("panels", "raw", "prior-sheet", "prior-grades"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--grades", type=Path)
    p.add_argument("--deletion-raw", type=Path)
    p.add_argument("--deletion-grades", type=Path)
    p.add_argument("--extra", action="append", nargs=2, metavar=("MODEL", "RAW"))
    p.add_argument("--extra-grades", action="append", type=Path, default=[])
    p.add_argument("--example", type=Path)
    p.add_argument("--example-grades", type=Path)
    args = p.parse_args()
    panels = [json.loads(x) for x in args.panels.read_text().splitlines()]
    rows = read_panels(panels)
    raw = collect(rows, [json.loads(x) for x in args.raw.read_text().splitlines()])
    earlier = prior_grades(rows, args.prior_sheet.read_text(), json.loads(args.prior_grades.read_bytes()))
    grades = json.loads(args.grades.read_bytes()) if args.grades else None
    decisions = blind(rows, known(rows, earlier), grades)
    if grades is None:
        return
    if args.deletion_raw:
        deletion_grades = json.loads(args.deletion_grades.read_bytes()) if args.deletion_grades else None
        result = deletion(panels, rows, decisions, json.loads(args.deletion_raw.read_bytes()),
                          deletion_grades)
        if result is not None:
            print(json.dumps(result, indent=2))
        return
    for i, (name, path) in enumerate(args.extra or []):
        if name in next(iter(rows.values()))["arms"]:
            raise ValueError("Duplicate arm")
        add_runs(rows, raw, {name: json.loads(Path(path).read_bytes())})
        extra = json.loads(args.extra_grades[i].read_bytes()) if i < len(args.extra_grades) else None
        decisions = blind(rows, known(rows, decisions), extra)
        if extra is None:
            return
    if args.example:
        compare_example(rows, json.loads(args.example.read_bytes()))
        extra = json.loads(args.example_grades.read_bytes()) if args.example_grades else None
        decisions = blind(rows, known(rows, decisions), extra)
        if extra is None:
            return
    print(json.dumps(measure(rows, decisions), indent=2))


if __name__ == "__main__":
    main()

# tensor64-training-lead · Codex GPT-6 · 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-dlq.12.53.1
