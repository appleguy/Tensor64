"""Blind only new V8 final answers and compare same-history expert choices on the PC."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from active_experts import BASE, BLOB, REVISION, STOP
from weight_affine import LLAMA_PIN
from weight_pair import Q4
from weight_review import blinded, final, labels, paired_pvalue


def read_tsv(path):
    """Read a single worker group. A missing or duplicated prediction invalidates the group."""
    answers, steps, stats = {}, {}, []
    for line in path.read_text().splitlines():
        tag, *row = line.split("\t")
        if tag == "OUT":
            name, encoded, payload = row
            ids = list(map(int, encoded.split(",")))
            assert name not in answers and not set(ids[:-1]).intersection(STOP)
            answers[name] = dict(ids=ids, stop=ids[-1] in STOP,
                                 text=bytes.fromhex(payload).decode("utf8", "replace"))
        elif tag == "STEP":
            name, index, predicted, route = row
            key = name, int(index)
            assert key not in steps
            steps[key] = int(predicted), route
        elif tag == "STAT":
            vectors, outputs, changed, squared, maximum = row
            stats.append((int(vectors), int(outputs), int(changed), float(squared), float(maximum)))
        else:
            raise ValueError(f"Unknown record {tag}")
    assert answers and stats
    return answers, steps, stats


def panel(root, name):
    directory = root / name
    saved = json.loads((directory / "sweep.json").read_bytes())
    assert saved["llama"] == LLAMA_PIN and saved["revision"] == REVISION
    assert saved["cache"] == "f16/f16" and saved["cap"] == 128
    assert saved["hashes"]["Q4"] == Q4 and saved["hashes"]["Q8"] == BLOB
    return saved["rows"], json.loads((directory / "grades.json").read_bytes())


def collect(directory):
    """Retain old grades by (prompt, stop, final text), never by arm or by slot alone."""
    root = directory.parent
    generation, _, _ = read_tsv(directory / "seven.tsv")
    observed, _, _ = read_tsv(directory / "observe.tsv")
    open_rows, open_grades = panel(root, "open-precision")
    available = labels(open_rows, open_grades)
    known, rows, questions = {}, {}, {}
    for name, folder, source in (("open", "open-mixed", "open-precision"),
                                  ("confirm", "confirm", "confirm")):
        old, grades = panel(root, folder)
        keys = {k: (q, g) for k, q, g in (line.split("\t", 2) for line in
                                         (root / source / "panel.tsv").read_text().splitlines())}
        assert keys.keys() == old.keys() and not (keys.keys() & questions.keys())
        questions.update(keys)
        if name == "open":
            assert all(r["prompt"] == open_rows[k]["prompt"] for k, r in old.items())
            known.update(available)
        known.update(labels(old, grades, available if name == "open" else None))
        answers, _, _ = read_tsv(directory / (name + ".tsv"))
        check, _, _ = read_tsv(directory / (name + "-check.tsv"))
        assert check.keys() == {k for k, a in answers.items()
                                if a["ids"] != old[k[2:]]["arms"]["V8"]["ids"]}
        if name == "open":
            for k in BASE:
                assert "A-" + k not in answers
                answers["A-" + k] = generation["Rf-" + k]
                check["A-" + k] = observed["Rf-" + k]
        assert answers.keys() == {"A-" + k for k in old}
        for k, r in old.items():
            assert r["question"] == questions[k][0]
            base, new = r["arms"]["V8"], answers["A-" + k]
            if "A-" + k in check:
                assert all(check["A-" + k][f] == base[f] for f in ("ids", "text", "stop"))
            for a in (base, new):
                assert len(a["ids"]) + len(r["prompt"]) <= 128
                assert a["stop"] or len(a["ids"]) + len(r["prompt"]) == 128
            rows[k] = dict(panel=name, arms={"native": base, "affine": new})
    return rows, questions, known


def review_set(rows, known):
    # Use both versions as blind candidates, then keep every existing judgment.
    return {k: r for k, r in rows.items() if any(a["stop"] and final(a) and
            (k, a["stop"], final(a)) not in known for a in r["arms"].values())}


def emit_blind(subset, questions):
    for key, slot, stop, text, _ in blinded(subset):
        if slot == "A":
            print(key, *questions[key], sep="\t")
        print(slot, "stop" if stop else "limit", json.dumps(text, ensure_ascii=False), sep="\t")


def score_answers(rows, grades, known):
    chosen = labels(review_set(rows, known), grades)
    chosen.update(known)
    results = {}
    for group in ("open", "confirm"):
        subset = {k: r for k, r in rows.items() if r["panel"] == group}
        deltas, counts = Counter(), Counter(prompts=len(subset))
        for k, r in subset.items():
            base, new = r["arms"]["native"], r["arms"]["affine"]
            counts["changed_ids"] += base["ids"] != new["ids"]
            counts["changed_final"] += final(base) != final(new)
            hits = []
            for model, a in r["arms"].items():
                counts[model + "_stops"] += a["stop"]
                correct = bool(a["stop"] and final(a) and chosen[k, a["stop"], final(a)])
                counts[model + "_useful"] += correct
                hits.append(correct)
            counts["gains"] += hits == [False, True]
            counts["losses"] += hits == [True, False]
            deltas[k[:-1] if group == "confirm" else k] += hits[1] - hits[0]
        results[group] = dict(**counts, items=len(deltas), paired_p=paired_pvalue(deltas.values()))
    return results


def route_rows(directory):
    """Restore input IDs from the prompt and actual consumed tokens, including the forced tape."""
    original = directory.parent / "routes" / "routes.tsv"
    saved, _ = panel(directory.parent, "open-mixed")
    native = {}
    for line in original.read_text().splitlines():
        tag, name, bits, mode, index, token, predicted, route = line.split("\t")
        assert tag == "STEP"
        if bits == "4":
            key = ("Rm-" if mode == "matched" else "Rf-") + name, int(index)
            assert key not in native
            native[key] = int(token), int(predicted), route
    observed, unchanged, _ = read_tsv(directory / "observe.tsv")
    answers, steps, stats = read_tsv(directory / "seven.tsv")
    assert unchanged == {k: v[1:] for k, v in native.items()}
    assert observed.keys() == answers.keys() == {p + k for k in BASE for p in ("Rm-", "Rf-")}
    counts = Counter(observer_steps=len(native))
    lines = []
    for name in BASE:
        prompt = saved[name]["prompt"]
        for mode, key in (("matched", "Rm-" + name), ("free", "Rf-" + name)):
            consumed = answers[key]["ids"]
            assert len(consumed) + len(prompt) <= 128
            if mode == "matched":
                assert consumed == observed[key]["ids"]
            else:
                assert consumed == [steps[key, i][0] for i in range(len(consumed))]
                counts["free_changed"] += consumed != observed[key]["ids"]
                counts["free_decode"] += len(consumed) - 1
            for i, token in enumerate([prompt[-1]] + consumed[:-1]):
                pred, route = steps[key, i]
                positions = 1 if i else len(prompt)
                groups = parse_route(route, positions)
                lines.append(f"STEP\t{name}\t4\t{mode}\t{i}\t{token}\t{pred}\t{route}")
                if mode != "matched":
                    continue
                history, original_pred, raw = native[key, i]
                assert history == token
                stage = "decode" if i else "prefill"
                # One next-ID comparison per invocation, 12 routing decisions per input token.
                counts[stage + "_steps"] += 1
                counts[stage + "_tokens"] += positions
                counts[stage + "_next_changed"] += pred != original_pred
                control = parse_route(raw, positions)
                for a, b in zip(control, groups, strict=True):
                    counts[stage + "_layers"] += 1
                    counts[stage + "_ordered"] += a != b
                    counts[stage + "_sets"] += set(a) != set(b)
                    counts[stage + "_replaced"] += len(set(a) - set(b))
    assert len(lines) == len(steps)
    outputs = sum(s[1] for s in stats)
    counts.update(activation_blocks=sum(s[0] for s in stats), q4_outputs=outputs,
                  q4_nonidentical=sum(s[2] for s in stats), max_abs=max(s[4] for s in stats),
                  rms=math.sqrt(sum(s[3] for s in stats) / outputs))
    return lines, dict(counts)


def parse_route(raw, tokens):
    ids = tuple(map(int, raw.split(",")))
    groups = [ids[i:i+4] for i in range(0, len(ids), 4)]
    if len(ids) != tokens * 48 or any(len(set(g)) != 4 or min(g) < 0 or max(g) >= 24 for g in groups):
        raise ValueError("Expected the four distinct expert IDs at every layer and position")
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--grades", type=Path, help="Use only after a blinded read")
    parser.add_argument("--trace", action="store_true", help="Emit affine STEP rows in v6_trace format")
    args = parser.parse_args()
    if args.trace:
        print(*route_rows(args.directory)[0], sep="\n")
        return
    rows, questions, known = collect(args.directory)
    if args.grades:
        results = score_answers(rows, json.loads(args.grades.read_bytes()), known)
        results["route"] = route_rows(args.directory)[1]
        print(json.dumps(results, indent=2))
    else:
        emit_blind(review_set(rows, known), questions)


if __name__ == "__main__":
    main()
# tensor64-training-lead · Codex GPT-6 · 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-dlq.12.45.21.8
