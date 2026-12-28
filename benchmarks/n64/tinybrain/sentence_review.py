"""Blind the visible reply for a held two-sentence test, including rendered selections.

Read 64 forward and 64 reversed prompts in JSONL order. Native scores are six
JSONL objects, forward then reverse for each of crossed, quote and select.
"""

import argparse
import json
from pathlib import Path

from placement_review import BINDING, blind_sheet, measure, obvious
from visitor_review import dense
from weight_review import labels

EXPORTS = {
    "short": BINDING["crossed"],
    "quote": "8977335671bd27d66ac50c329f74ee331c34a70cfb08b11f98d1c2de85cfd911",
    "select": "02e763483c126a74dd36ff23907652244d64d036b7c2a5a402bd7815aa9d3ec2",
}
PINS = (
    "9953c67ee29a6ff11db2df3968a4408fe651ecabaa204284b94e83d54f1e0d79",
    "655cbcee5cb18f6208d21c591cc4ad92994d727d9d022526645645648894ee87",
)
CUE = "Question: Use only the passage. If the answer is missing, reply Unknown. "


def sentences(prompt):
    if not prompt.startswith(CUE) or not prompt.endswith("?\nAnswer:"):
        raise ValueError("Unexpected prompt framing")
    a, b, q = prompt[len(CUE):].removesuffix("\nAnswer:").split(". ")
    return (a + ".", b + "."), q


def render(item, choices, position):
    """Show exactly the selected sentence, without consulting gold to choose it."""
    raw = item["text"].strip()
    if not item["stop"] or raw not in ("1", "2"):
        return dict(item, text="", valid=False, right=False)
    i = int(raw) - 1
    return dict(item, text=choices[i], valid=True, right=i == position)


def collect(panels, native, dense_rows):
    if len(panels) != 128 or len(native) != 6:
        raise ValueError("Missing panel or model")
    rows, prompts = {}, {}
    for i, q in enumerate(panels):
        order, slot = divmod(i, 64)
        k = f"binding-{order}-{q['id']}"
        prompts[k] = q["prompt"].removeprefix("Question: ").removesuffix("\nAnswer:")
        choices, question = sentences(q["prompt"])
        if (q["context"], q["subject"], q["swap"]) != (slot // 4, slot // 2 % 2, slot % 2):
            raise ValueError("Missing or reordered situation")
        if order:
            before = panels[slot]
            other, before_q = sentences(before["prompt"])
            if choices != other[::-1] or question != before_q or any(
                    q[f] != before[f] for f in before if f != "prompt"):
                raise ValueError("Reversal changed the question or label")
        position = q["subject"] ^ order
        if (q["answer"] not in choices[position] or q["foil"] not in choices[1-position]
                or q["answer"] in choices[1-position] or q["foil"] in choices[position]):
            raise ValueError("Ambiguous evidence assignment")
        arms = {}
        for j, (model, export) in enumerate(EXPORTS.items()):
            d = native[j * 2 + order]
            if (d["export_sha256"] != export or d["panel_sha256"] != PINS[order]
                    or d["cap"] != 40 or d["precision"] != "bf16" or d["step"] != 128
                    or len(d["records"]) != 64):
                raise ValueError("Wrong export or panel")
            r = d["records"][slot]
            if (any(r[f] != v for f, v in q.items()) or r["prompt_tokens"] + 40 > 128
                    or r["length"] != len(r["tokens"]) + int(r["stop"] is not None)
                    or not 0 < r["length"] <= 40):
                raise ValueError("Mismatched turn")
            item = dict(prompt=r["prompt_tokens"], generated=r["length"],
                        stop=r["stop"] is not None and r["length"] < 40, text=r["text"])
            if model == "select":
                item = render(item, choices, position)
            arms[model] = item
        rows[k] = dict(q, order=order, arms=arms, source=choices[position])
    chat = dense(dense_rows, prompts, max_new=40)
    if len(rows) != len(panels) or rows.keys() != chat.keys():
        raise ValueError("Incomplete dense or native data")
    for k, r in rows.items():
        r["arms"]["dense"] = chat[k]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "panels", "dense"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--grades", type=Path)
    args = parser.parse_args()

    def read(path):
        return [json.loads(x) for x in path.read_text().splitlines()]

    rows = collect(read(args.panels), read(args.native), json.loads(args.dense.read_bytes()))
    known = obvious(rows)
    if not args.grades:
        return blind_sheet(rows, known)
    known.update(labels(rows, json.loads(args.grades.read_bytes()), known))
    result = measure(rows, known, [("quote", "short"), ("select", "short"),
                                   ("select", "quote"), ("dense", "short")])
    for key in ("valid", "right"):
        result["stats"]["select"][key] = sum(r["arms"]["select"][key] for r in rows.values())
    for name in EXPORTS:
        result["stats"][name]["verbatim"] = sum(
            r["arms"][name]["stop"] and r["arms"][name]["text"].strip() == r["source"]
            for r in rows.values())
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

# tensor64-training-lead · Codex GPT-6 · 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-dlq.12.53.1
