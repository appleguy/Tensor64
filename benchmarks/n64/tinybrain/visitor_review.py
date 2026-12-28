"""Blind native visitor answers and count all 128-budget work, including misses."""
import argparse
from collections import Counter
from itertools import accumulate
import json
from pathlib import Path

from weight_review import blinded, final, labels, paired_pvalue


def affine(path):
    """Count reasoning through its closing tag and include unfinished reasoning."""
    prompts, answers, pieces = {}, {}, {}
    for line in path.read_text().splitlines():
        tag, key, *fields = line.split("\t")
        if tag == "STAT":
            continue
        target = {"PROMPT": prompts, "OUT": answers, "BYTES": pieces}[tag]
        if key in target:
            raise ValueError(f"Duplicate {tag} for {key}")
        if tag == "BYTES":
            pieces[key] = list(map(int, fields))
        else:
            ids = list(map(int, fields[0].split(",")))
            if tag == "OUT":
                answers[key] = (ids, bytes.fromhex(fields[1]))
            else:
                prompts[key] = ids
    if not prompts or not prompts.keys() == answers.keys() == pieces.keys():
        raise ValueError("Missing prompt, reply or token boundaries")
    result = {}
    for key, (ids, raw) in answers.items():
        sizes = pieces[key]
        stop = ids[-1] in (1, 7)
        if (len(sizes) != len(ids) or sum(sizes) != len(raw)
                or (stop and sizes[-1]) or {1, 7}.intersection(ids[:-1])):
            raise ValueError("Invalid token boundaries or early stop")
        end = raw.rfind(b"</think>")
        reasoning = 0
        if end >= 0:
            reasoning = next(i for i, n in enumerate(accumulate(sizes), 1)
                             if n >= end + len(b"</think>"))
        if b"<think>" in (raw if end < 0 else raw[end:]):
            reasoning = len(ids) - stop
        result[key] = dict(prompt=len(prompts[key]), input_ids=prompts[key], first=ids[0],
                           generated=len(ids), reasoning=reasoning,
                           header=0, stop=stop, text=raw.decode("utf8", "replace"))
    return result


def direct(original, changed):
    """Only initial think openers can change. Every other greedy answer is identical."""
    if changed.keys() != {key for key, r in original.items() if r["first"] == 13}:
        raise ValueError("Missing affected requests or included unchanged controls")
    for key, r in changed.items():
        if r["first"] == 13 or r["input_ids"] != original[key]["input_ids"]:
            raise ValueError("Unmasked opener or altered prompt")
    return {**original, **changed}


def dense(rows, prompts, max_new=128):
    """Haidass publisher chat. Suppress only the fixed header and terminal for review."""
    result = {}
    for row in rows:
        key, ids = row["id"], row["ids"]
        prefix = f"<|im_start|>user\n{prompts[key]}<|im_end|>\n<|im_start|>assistant\n"
        n = len(row["prompt_ids"])
        if (key in result or row["prompt"] != prompts[key] or row["prefix"] != prefix
                or row["budget"] != min(max_new, 128 - n) or not 0 < len(ids) <= row["budget"]
                or row["mode"] != "chatml"):
            raise ValueError("Changed prompt, budget or duplicate key")
        text = row["text"]
        stop = ids[-1] in (0, 36801)
        if (stop != (row["end"] == "stop") or row["terminal_id"] != (ids[-1] if stop else None)
                or {0, 36801}.intersection(ids[:-1])):
            raise ValueError("Unrecognized dense termination")
        if stop:
            suffix = "<|im_end|>" if ids[-1] == 36801 else "<|endoftext|>"
            if not text.endswith(suffix):
                raise ValueError("Check terminal decoding")
            text = text.removesuffix(suffix)
        header = 0
        if ids[:3] == [27179, 1938, 26]:
            if not text.startswith("Final answer:"):
                raise ValueError("Check label decoding")
            text, header = text[len("Final answer:"):], 3
        if "<think>" in text or "</think>" in text:
            raise ValueError("Token boundaries needed for dense reasoning")
        result[key] = dict(prompt=n, generated=len(ids), reasoning=0, header=header, stop=stop, text=text)
    return result


def combine(panel, arms):
    if any(panel.keys() != arm.keys() for arm in arms.values()):
        raise ValueError("Different prompt IDs")
    rows = {}
    for key, (question, rubric) in panel.items():
        models = {name: arm[key] for name, arm in arms.items()}
        for r in models.values():
            total = r["prompt"] + r["generated"]
            if total > 128 or (not r["stop"] and total != 128):
                raise ValueError("Wrong total token limit")
        rows[key] = {"question": question, "rubric": rubric, "arms": models}
    return rows


def summarize(rows, lookup):
    pairs = sorted({k[:-2] for k in rows})
    if set(rows) != {p + x for p in pairs for x in ("-a", "-b")}:
        raise ValueError("Expected paired wordings")
    stats, accepted, complete = {}, {}, {}
    for model in next(iter(rows.values()))["arms"]:
        group = {k: row["arms"][model] for k, row in rows.items()}
        good = accepted[model] = {k for k, r in group.items() if lookup[k, r["stop"], final(r)]}
        both = complete[model] = {p for p in pairs if all(p + x in good for x in ("-a", "-b"))}
        m = stats[model] = {name: sum(r[name] for r in group.values())
                            for name in ("prompt", "generated", "reasoning", "header", "stop")}
        m["visible"] = m["generated"] - m["reasoning"] - m["header"] - m["stop"]
        m["caps"] = len(rows) - m["stop"]
        m["n_reasoning"] = sum(r["reasoning"] > 0 for r in group.values())
        m["useful"], m["both"] = len(good), len(both)
        m["by_task"] = dict(Counter(k[0] for k in good))
        m["both_by_task"] = dict(Counter(p[0] for p in both))
        m["all_positions"] = m["prompt"] + m["generated"]
        m["positions_per_useful"] = m["all_positions"] / len(good) if good else None
        m["generated_per_useful"] = m["generated"] / len(good) if good else None
        m["max_total"] = max(r["prompt"] + r["generated"] for r in group.values())
        m["complete_ids"] = sorted(both)
    stats["contrasts"] = {}
    for a, left in accepted.items():
        for b, right in accepted.items():
            if a == b:
                break
            delta = [sum(int(p+x in left) - int(p+x in right) for x in ("-a", "-b")) for p in pairs]
            stats["contrasts"][a + "_vs_" + b] = dict(
                gains=sorted(left-right), losses=sorted(right-left), paired_p=paired_pvalue(delta),
                both_gains=sorted(complete[a]-complete[b]), both_losses=sorted(complete[b]-complete[a]),
                both_p=paired_pvalue([int(p in complete[a])-int(p in complete[b]) for p in pairs]))
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("affine", type=Path)
    parser.add_argument("dense", type=Path)
    parser.add_argument("--grades", type=Path)
    parser.add_argument("--low-bit", type=Path)
    parser.add_argument("--direct", type=Path)
    parser.add_argument("--new-grades", type=Path)
    parser.add_argument("--kv", type=Path, help="Compare a change in KV precision with --low-bit")
    parser.add_argument("--kv-grades", type=Path)
    args = parser.parse_args()
    panel = {}
    for line in args.panel.read_text().splitlines():
        key, prompt, rubric = line.split("\t")
        if key in panel:
            raise ValueError("Duplicate question")
        panel[key] = prompt, rubric
    prompts = {k: p for k, (p, _) in panel.items()}
    arms = dict(v8=affine(args.affine), haidass=dense(json.loads(args.dense.read_bytes()), prompts))
    rows = combine(panel, arms)
    prior = labels(rows, json.loads(args.grades.read_bytes())) if args.grades else None
    if args.direct and args.low_bit:
        parser.error("Judge each new comparison against the same original answers separately")
    if args.low_bit or args.direct:
        if not prior:
            parser.error("Provide original --grades to reuse identical answers")
        if args.direct:
            arms["direct"] = direct(arms["v8"], affine(args.direct))
        else:
            arms["low_bit"] = dense(json.loads(args.low_bit.read_bytes()), prompts)
        rows = combine(panel, arms)
    if args.new_grades:
        if not (args.low_bit or args.direct):
            parser.error("--new-grades requires a follow-up")
        prior.update(labels(rows, json.loads(args.new_grades.read_bytes()), prior))
    if args.kv:
        if not (args.low_bit and args.new_grades):
            parser.error("Reuse --low-bit with --new-grades before judging --kv")
        arms["kv"] = dense(json.loads(args.kv.read_bytes()), prompts)
        rows = combine(panel, arms)
    if args.kv_grades:
        if not args.kv:
            parser.error("--kv-grades requires --kv")
        prior.update(labels(rows, json.loads(args.kv_grades.read_bytes()), prior))
    if (not prior or ((args.low_bit or args.direct) and not args.new_grades)
            or (args.kv and not args.kv_grades)):
        for k, slot, stop, text, _ in blinded(rows, prior):
            if slot == "A":
                print(k, *panel[k], sep="\t")
            print(slot, "stop" if stop else "limit", json.dumps(text, ensure_ascii=False), sep="\t")
        return
    print(json.dumps(summarize(rows, prior), indent=2))


if __name__ == "__main__":
    main()

# tensor64-training-lead · Codex GPT-6 · 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-dlq.12.53.1
