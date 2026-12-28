"""Blind ordinary KLM replies and charge every position including failed turns."""
import argparse
import json
from pathlib import Path

from live_cost import add_prices, price_option
from visitor_review import summarize
from weight_review import blinded, labels, final


def native(r, prompt, *, compass=False):
    stop, reason, n = r["stop"], r["reason"], r["length"]
    expected = ({0: "eos", 199: "lf", 649: "lf", 1319: "lf", 1936: "lf", 1990: "lf", None: "cap"}
                if compass else {2: "eos", 201: "lf", 917: "lf", None: "cap"})
    if (r["prompt"] != f"Question: {prompt}\nAnswer:" or expected[stop] != reason
            or n != len(r["tokens"]) + (stop is not None)
            or not 0 < n <= 40 or (stop is None and n != 40)):
        raise ValueError("Bad native framing or termination")
    return record(r["prompt_tokens"], n, reason, r["text"])


def record(p, n, end, text):
    if not 0 < p <= 128 - n:
        raise ValueError("Outside 128 total positions")
    return dict(prompt=p, generated=n, reasoning=0, header=0, stop=end != "cap",
                reason=end, text=text.strip())


def public(r, *, first_line=False, extended=False, cap=40):
    ids, p, end = r["ids"], len(r["prompt_ids"]), r["end"]
    if extended and end == "context":
        end = "cap"
    chat = r["mode"] == "chat"
    eos = {2: "<eos>", 4097: "<|im_end|>"} if chat else {2: "<eos>"}
    lf = next((i for i, x in enumerate(ids) if x in (201, 917)), None)
    limit = 128 - p if extended else cap
    if (not 0 < len(ids) <= limit or (end == "cap" and len(ids) != limit)
            or r["terminal_id"] != (None if end == "cap" else ids[-1])
            or set(ids[:-1]) & eos.keys() or any(x >= 4100 for x in ids)
            or (not chat and lf is not None and lf != len(ids)-1)):
        raise ValueError("Invalid stop or reply budget")
    expected = "eos" if ids[-1] in eos else "lf" if not chat and lf is not None else "cap"
    text = r["text"]
    if expected != end or (lf is not None) != ("\n" in text):
        raise ValueError("Stop contradicts raw IDs")
    if first_line and lf is not None:
        return record(p, lf+1, "lf", text.partition("\n")[0])
    if end == "eos":
        marker = eos[ids[-1]]
        if not text.endswith(marker):
            raise ValueError("Inconsistent decoded terminator")
        text = text.removesuffix(marker)
    return record(p, len(ids), end, text)


def eligible(rows):
    # A cap and an empty line always miss. Never train the graders on fragments.
    return {k: dict(row, arms={m: a for m, a in row["arms"].items() if a["stop"] and final(a)})
            for k, row in rows.items()}


def review(rows, known):
    for k, slot, _, text, _ in blinded(eligible(rows), known):
        if slot == "A":
            print(k, rows[k]["question"], rows[k]["rubric"], sep="\t")
        print(slot, "stop", json.dumps(text, ensure_ascii=False), sep="\t")


def score(rows, known):
    for k, r in rows.items():
        for a in r["arms"].values():
            if not a["stop"] or not final(a):
                known[k, a["stop"], final(a)] = False
    result = summarize(rows, known)
    for m in next(iter(rows.values()))["arms"]:
        stats = result[m]
        group = {k: r["arms"][m] for k, r in rows.items()}
        stats["clear_ids"] = [k for k, a in group.items() if known[k, a["stop"], final(a)]]
        stats["empty"] = sum(a["stop"] and not final(a) for a in group.values())
        # A merged punctuation + LF piece is one stop decision.
        for field, keys in [("by_task", stats["clear_ids"]), ("both_by_task", stats["complete_ids"])]:
            stats[field] = {t: sum(k.removeprefix("v32-").startswith(t) for k in keys) for t in "emar"}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    price_option(parser)
    parser.add_argument("--arm", action="append", required=True, help="name=path in grading order")
    parser.add_argument("--grades", action="append", default=[], help="last-arm=grades.json per round")
    args = parser.parse_args()
    rows = {}
    for line in args.panel.read_text().splitlines():
        k, q, rubric = line.split("\t")
        rows[k] = dict(question=q, rubric=rubric, arms={})
    if len(rows) != 32:
        raise ValueError("Expected Visitor32")
    known, initial, lengths = {}, {}, {}
    rounds = dict(x.split("=", 1) for x in args.grades)
    for spec in args.arm:
        name, filename = spec.split("=", 1)
        data = json.loads(Path(filename).read_bytes())
        items = data["records"] if isinstance(data, dict) else data
        if [r["id"] for r in items] != list(rows):
            raise ValueError("Different ordered prompt IDs")
        for r in items:
            key = r["id"]
            q, arms = rows[key]["question"], rows[key]["arms"]
            if isinstance(data, dict):
                arms[name] = native(r, q, compass=name.startswith("compass"))
            else:
                if r["mode"] not in ("base", "chat"):
                    raise ValueError("Expected base or chat")
                source = (r["mode"], key)
                extended = name.endswith("_full")
                prev = initial[source] if extended else initial.setdefault(source, r)
                if (r["prompt_ids"] != prev["prompt_ids"] or r["ids"][:len(prev["ids"])] != prev["ids"]
                        or (extended and prev["end"] != "cap" and prev["ids"] != r["ids"])):
                    raise ValueError("Saved prefix changed")
                arms[name] = public(r, extended=extended)
                if name == "chat":
                    arms["chat_lf"] = public(r, first_line=True)
            p = arms[name]["prompt"]
            group = "compass" if name.startswith("compass") else "klm"
            if (isinstance(data, dict) or r["mode"] == "base") and lengths.setdefault((group, key), p) != p:
                raise ValueError("Base and native prompt lengths disagree")
        if name in rounds:
            grades = json.loads(Path(rounds.pop(name)).read_bytes())
            known.update(labels(eligible(rows), grades, known))
    if rounds:
        raise ValueError("Unknown grading round")
    if any(blinded(eligible(rows), known)):
        review(rows, known)
    else:
        stats = score(rows, known)
        add_prices(rows, stats, args.price)
        print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
