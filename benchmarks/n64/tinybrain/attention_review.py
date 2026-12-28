"""Review fresh attention prompts. Keep each input order and each grading round distinct.

Supply the original JSONL question stream(s) followed by ordered --arm name=file
arguments. A native two-order arm takes two comma-separated score files. Use
--grades last-arm=path after each blind round. No model calls.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess

from haidass_support_review import blind, known, measure
from klm_visitor_review import public, record
from live_cost import add_prices, price_option
from visitor_review import affine, dense, direct
from weight_review import blinded, final

PINS = {
    "support": ("ac3f60ec6778f2064082086487007ffa4eaa6110f9896f480956bb384b807aa8",),
    "binding": ("d347ada29fdaf40533ea96fc734bf0974b7ea97eed4faa5cda4c9d7ab4aa5c06",
                "0f27995d645d1ae182f24e8b80d99d599dd50cb1e67ab266583c8b2efa2a08e1"),
    "span": ("ed096993054a3ef3c5b9649be509edb3e359f7fd8359b0bf01ccd2941309380c",),
    "front": ("ead346793afa52b5d6b9d13aca2b6adb4d436de9926ff5f0f074d212cd2d9c5d",),
    "short": ("be223b2c00f9fdea6605f598d8b74c12386ece2fd5b6f1b1b6e36cb6821cd3c2",),
}


def questions(panel, sources):
    rows = {}
    for order, (source, sha) in enumerate(zip(sources, PINS[panel], strict=True)):
        raw = source.read_bytes()
        if subprocess.check_output(["zhash", "-"], input=raw).decode().split()[0] != sha:
            raise ValueError("Question stream mismatch")
        for q in map(json.loads, raw.splitlines()):
            key, who = q["id"], q["subject"]
            if panel == "binding":
                key = f"binding-{order}-{key}"
                base, swap, pos = q["context"], q["swap"], order
            else:
                base, swap, pos = q["base"], q["assignment"], q["order"]
            mixed = panel == "support"
            axis = q["role"] if mixed else who
            location = "near" if axis ^ pos else "far"
            label = {"near": "later", "far": "earlier"}[location] if panel in ("front", "short") else location
            if key in rows or q.get("position", label) != label:
                raise ValueError("Duplicate ID or inconsistent position")
            rows[key] = dict(family="mixed" if mixed else "binding",
                             qid=(base, who, axis) if mixed else (base, who),
                             order=pos, assignment=swap, location=location,
                             prompt=q["prompt"], answer=q["answer"], arms={})
    if len(rows) != 128:
        raise ValueError("Incomplete panel")
    return rows


def public_pair(name, path, rows):
    if name == "v6":
        items = affine(path)
    elif name == "direct":
        items = direct({k: r["arms"]["v6"] for k, r in rows.items()}, affine(path))
    else:
        prompts = {k: r["prompt"].removeprefix("Question: ").removesuffix("\nAnswer:").replace(
                       "\nQuestion: ", " Question: ")
                   for k, r in rows.items()}
        items = dense(json.loads(path.read_bytes()), prompts)
    if items.keys() != rows.keys():
        raise ValueError("Incomplete publisher arm")
    for k, a in items.items():
        total = a["prompt"] + a["generated"]
        if not 0 < a["generated"] or total > 128 or (not a["stop"] and total != 128):
            raise ValueError("Invalid publisher limit")
        rows[k]["arms"][name] = a


def relocate(rows, front, *, remove=False):
    """Keep the same question, assignments and facts. Allow new token lengths."""
    if rows.keys() != front.keys():
        raise ValueError("Different relocation IDs")
    for key, after in front.items():
        before = rows[key]
        first, _, rest = before["prompt"].partition(". ")
        filler, _, second = rest.rpartition(". ")
        expected = f"{first}. {second}" if remove else f"{filler}. {first}. {second}"
        if (not filler or after["prompt"] != expected
                or any(after[k] != before[k] for k in ("qid", "assignment", "order", "location", "answer"))):
            raise ValueError("Expected only the unchanged filler to move")
        after["arms"] = before["arms"]
    return front


def placement_control(name):
    if name.endswith("-short"):
        return name.removesuffix("-short") + "-front"
    return "klm-base" if name == "klm-base-front" else name.removesuffix("-front") + "-mixed"


def placement_changes(rows, before, after):
    """Count changes by original fact order. Each row has exactly one binary outcome."""
    if before.keys() != rows.keys() or after.keys() != rows.keys():
        raise ValueError("Incomplete placement comparison")
    result = {}
    for position, label in (("far", "earlier"), ("near", "later")):
        keys = [key for key, row in rows.items() if row["location"] == position]
        gains = sum(after[k] and not before[k] for k in keys)
        losses = sum(before[k] and not after[k] for k in keys)
        result[label] = dict(n=len(keys), gains=gains, losses=losses, net=gains-losses)
    result["earlier_minus_later_net"] = result["earlier"]["net"] - result["later"]["net"]
    return result


def add_klm(name, paths, rows, panel):
    limit = 12 if panel in ("span", "front", "short") else 40
    if name in ("klm-base", "klm-base-front", "klm-base-short", "klm-suffix"):
        items = json.loads(paths[0].read_bytes())
        found = {r["id"]: r for r in items if r["id"] in rows}
        if found.keys() != rows.keys() or len({r["id"] for r in items}) != len(items):
            raise ValueError("Incomplete or duplicate public KLM replies")
        answers = {}
        for k, r in found.items():
            if name != "klm-suffix":
                rows[k]["klm_start"] = r["prompt_ids"], r["ids"]
                answers[k] = public(dict(r, mode="base"), cap=limit)
            else:
                if (rows[k]["klm_start"] != (r["prompt_ids"], [201]) or r["ids"][:1] != [201]
                        or r["saved_prefix_ids"] != 1 or not r["text"].startswith("\n")):
                    raise ValueError("Suffix must start from the exact saved LF")
                a = public(dict(r, mode="base", ids=r["ids"][1:], text=r["text"][1:]), cap=limit-1)
                if a["generated"] + a["prompt"] + 1 > 128:
                    raise ValueError("Suffix outside context")
                answers[k] = dict(a, generated=a["generated"] + 1, header=1)
    else:
        answers = {}
        identity = None
        for order, file in enumerate(paths):
            part = json.loads(file.read_bytes())
            ids = tuple(part[k] for k in ("export_sha256", "tokenizer_sha256", "step", "precision"))
            if identity is None:
                identity = ids
            if (ids != identity or part["precision"] != "bf16" or part["cap"] != limit
                    or part["generated"] != len(part["records"])):
                raise ValueError("Inconsistent native score")
            if part["panel_sha256"] != PINS[panel][order]:
                raise ValueError("Mismatched native panel")
            if limit == 12 and part["attention_window"] != ("full" if name.endswith("-full") else "mixed96"):
                raise ValueError("Wrong span mask")
            for r in part["records"]:
                k = f"binding-{order}-" + r["id"] if panel == "binding" else r["id"]
                end, length = r["reason"], r["length"]
                if (k in answers or rows[k]["prompt"] != r["prompt"] or rows[k]["answer"] != r["answer"]
                        or {None: "cap", 2: "eos", 201: "lf", 917: "lf"}[r["stop"]] != end
                        or length != len(r["tokens"]) + (end != "cap")
                        or not 0 < length <= limit or (end == "cap" and length != limit)):
                    raise ValueError("Invalid prompt, answer or termination")
                answers[k] = record(r["prompt_tokens"], length, end, r["text"])
                if limit == 12:
                    answers[k]["span_identity"] = ids
                if panel in ("front", "short"):
                    original = rows[k]["arms"].get(placement_control(name), {})
                    if original.get("span_identity") != ids:
                        raise ValueError("Expected a matching mixed-window checkpoint before relocation")
        if answers.keys() != rows.keys():
            raise ValueError("Incomplete native score")
    for k, a in answers.items():
        row = rows[k]
        if row.setdefault("klm_prompt", a["prompt"]) != a["prompt"]:
            raise ValueError("Native and public KLM prompt lengths differ")
        row["arms"][name] = a


def position_counts(rows, decisions, name):
    """On absent turns position means the same-relation distractor's position."""
    counts = Counter()
    paired = {}
    visible_known = True
    for k, r in rows.items():
        a = r["arms"][name]
        code = decisions[k, a["stop"], final(a)]
        group = ("supported" if r["answer"] else "absent") + "_" + r["location"]
        counts[group + "_n"] += 1
        counts[group + "_" + code] += 1
        if r["answer"]:
            key = (r["qid"], r["assignment"])
            paired.setdefault(key, {})[r["location"]] = code == "G"
        counts["reasoning"] += a["reasoning"]
        counts["visible"] += a["generated"] - a["reasoning"] - a["header"] - a["stop"]
        counts["empty_stop"] += a["stop"] and not final(a)
        counts["cap_only_reasoning"] += not a["stop"] and a["reasoning"] == a["generated"]
        visible_known &= not a.get("truncated", False)
        counts["cap_visible"] += not a["stop"] and bool(final(a))
        counts["supported_wrong_claim"] += bool(r["answer"]) and code == "V"
        counts["supported_other"] += bool(r["answer"]) and code == "E"
        counts["supported_caps"] += bool(r["answer"]) and code == "T"
    if not visible_known:
        del counts["cap_visible"]
    for positions in paired.values():
        if len(positions) == 2:
            label = ("both" if positions["near"] and positions["far"] else
                     "near_only" if positions["near"] else "far_only" if positions["far"] else "neither")
            counts["location_pair_" + label] += 1
    if name.endswith(("-front", "-short")):
        return {k.replace("far", "earlier").replace("near", "later"): v for k, v in counts.items()}
    return dict(counts)


def capped(rows, limit):
    """Read a shorter budget from saved greedy continuations. Never grade cut text."""
    result = {}
    for k, r in rows.items():
        arms = {}
        for name, a in r["arms"].items():
            if a["generated"] > limit:
                a = dict(a, stop=False, generated=limit, text="", truncated=True,
                         reasoning=min(a["reasoning"], limit))
            arms[name] = a
        result[k] = dict(r, arms=arms)
    return result


def results(rows, decisions, control):
    models = list(next(iter(rows.values()))["arms"])
    if control not in models:
        raise ValueError("Unknown comparison control")
    for r in rows.values():
        arms = r["arms"]
        r["arms"] = {control: arms[control], **arms}
    family = next(iter(rows.values()))["family"]
    stats = measure(rows, decisions, control=control)[family]
    def code(k, model):
        a = rows[k]["arms"][model]
        return decisions[k, a["stop"], final(a)]
    def claims(model):
        return {k for k, r in rows.items() if not r["answer"] and code(k, model) == "V"}
    before = claims(control)
    for name in models:
        stats[name].update(position_counts(rows, decisions, name))
        if name.endswith(("-front", "-short")):
            # Shared blind rounds can contain multiple models. Compare each to its own original.
            baseline = placement_control(name)
            if baseline not in models:
                raise ValueError("Missing original arm for " + name)
            stats[name]["placement_control"] = baseline
            stats[name]["placement"] = placement_changes(
                rows, {k: code(k, baseline) == "G" for k in rows}, {k: code(k, name) == "G" for k in rows})
        if name != control:
            new = claims(name) - before
            stats[name]["new_claims"] = sorted(new)
            stats[name]["removed_claims"] = sorted(before - claims(name))
            stats[name]["new_claims_by_previous_grade"] = dict(Counter(code(k, control) for k in new))
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=("support", "binding", "span"))
    p.add_argument("questions", type=Path, nargs="+")
    p.add_argument("--arm", action="append", required=True)
    p.add_argument("--grades", action="append", default=[])
    p.add_argument("--control")
    p.add_argument("--front-panel", type=Path, help="Append relocated arms named *-front after span controls")
    p.add_argument("--short-panel", type=Path, help="Append *-short after the same model's *-front arm")
    price_option(p)
    p.add_argument("--visible", metavar="MODEL", help="Separate diagnostic for capped visible fragments")
    p.add_argument("--fragments", type=Path, help="Capped visible grades for the control, separate from stops")
    args = p.parse_args()
    rows = questions(args.panel, args.questions)
    original = rows
    panel = args.panel
    rounds = dict(s.split("=", 1) for s in args.grades)
    notes = {}
    for spec in args.arm:
        name, value = spec.split("=", 1)
        if name in next(iter(rows.values()))["arms"]:
            p.error("Duplicate model")
        if name.endswith("-front") and panel == "span":
            if not args.front_panel:
                p.error("Missing --front-panel")
            rows = relocate(rows, questions("front", [args.front_panel]))
            panel = "front"
        if name.endswith("-short") and panel == "front":
            if not args.short_panel:
                p.error("Missing --short-panel")
            # All arms share their answer dictionary, but prompt lengths are placement-specific.
            rows = relocate(original, questions("short", [args.short_panel]), remove=True)
            panel = "short"
        if name.endswith("-front") != (panel == "front") or name.endswith("-short") != (panel == "short"):
            p.error("List the original, front and short arms in order")
        if ((name in ("haidass", "v6", "direct") and args.panel == "support")
                or (name == "haidass" and args.panel == "binding")):
            public_pair(name, Path(value), rows)
        else:
            add_klm(name, [Path(s) for s in value.split(",")], rows, panel)
        if args.visible:
            if name != args.visible or len(args.arm) != 1:
                p.error("Pass only the named model when reviewing fragments")
            # Expose visible fragments separately. Never use these as stopped successes.
            rows = {k: dict(r, arms={name: dict(a, stop=True)}) for k, r in rows.items()
                    if not (a := r["arms"][name])["stop"] and final(a)}
        notes = known(rows, notes)
        if name in rounds:
            grades = json.loads(Path(rounds.pop(name)).read_bytes())
            notes = blind(rows, notes, grades)
    if rounds:
        p.error("Unused grade file")
    if any(blinded(rows, notes)):
        blind(rows, notes)
        return
    if args.visible:
        result = Counter()
        for k, r in rows.items():
            group = "supported" if r["answer"] else "absent"
            result[group + "_" + notes[k, True, final(r["arms"][args.visible])]] += 1
        print(json.dumps(dict(result)))
        return
    control = args.control or args.arm[0].split("=", 1)[0]
    result = {"native": results(rows, notes, control)}
    add_prices(rows, result["native"], args.price)
    if args.fragments:
        fragments = {k: dict(r, arms={control: dict(a, stop=True)}) for k, r in rows.items()
                     if not (a := r["arms"][control])["stop"] and final(a)}
        codes = blind(fragments, known(fragments, {}), json.loads(args.fragments.read_bytes()))
        unsupported = {k for k, r in fragments.items() if not r["answer"]
                       and codes[k, True, final(r["arms"][control])] == "V"}
        for name, stats in result["native"].items():
            if name == control:
                stats["absent_claim_fragments"] = sorted(unsupported)
            else:
                stats["new_claims_already_visible"] = sorted(set(stats["new_claims"]) & unsupported)
    if any(a["generated"] > 40 for r in rows.values() for a in r["arms"].values()):
        short = capped(rows, 40)
        result["first40"] = results(short, known(short, notes), control)
        add_prices(short, result["first40"], args.price)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
