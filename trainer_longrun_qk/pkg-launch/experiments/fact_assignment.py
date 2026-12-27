"""Does swapping two related answers reduce their joint conditional likelihood?"""
import argparse
import csv
import json
import math
from pathlib import Path
import sys


# Disjoint zero-based row pairs chosen from the questions and keys, before scoring.
PAIRS = (
    (0, 1), (2, 3), (30, 31), (57, 58), (185, 186), (32, 33), (34, 188),
    (55, 56), (62, 64), (73, 74), (84, 85), (86, 87), (20, 96), (8, 9),
    (10, 99), (39, 105), (100, 103), (104, 107), (106, 112), (108, 110),
    (11, 113), (114, 115), (120, 121), (41, 125), (42, 127), (43, 129),
    (132, 133), (14, 44), (45, 143), (144, 145), (146, 147), (18, 93),
    (37, 95), (193, 194), (16, 155), (159, 160), (163, 166), (170, 171),
    (172, 177), (175, 176), (181, 182), (201, 202), (209, 210),
)
FACTS_SHA = "46a49dfb37740d8aa7e3702c9e3ed5f558c500ef9e8786fc077ce8acc0acc386"


def measure(lm, texts, gold, pairs=PAIRS):
    """Score both answers in both positions. Keep length and prior effects in the raw margins."""
    requests = []
    for pair in pairs:
        tails = []
        for i in pair:
            prefix = lm.tok_encode(texts[i])
            for j in pair:
                text = texts[i] + " " + gold[j]
                ids = lm.tok_encode(text)
                tail = ids[len(prefix):]
                if not prefix or not tail or ids[:len(prefix)] != prefix or len(ids) - 1 > lm.max_length:
                    raise ValueError("Expected an exact prompt prefix and an untruncated answer")
                if lm.tokenizer.decode(ids, skip_special_tokens=False) != text:
                    raise ValueError("Question and answer did not round-trip")
                tails.append(tail)
                requests.append((None, prefix, tail))
        if tails[:2] != tails[2:] or tails[0] == tails[1]:
            raise ValueError("Expected two distinct answer sequences shared across the two prompts")
    scores = [lp for lp, _ in lm._loglikelihood_tokens(requests)]
    if len(scores) != len(requests) or not all(map(math.isfinite, scores)):
        raise ValueError("Missing or non-finite likelihood")
    rows = []
    for k, pair in enumerate(pairs):
        # Row-major, question then answer. No EOS, LF, or per-token normalization.
        aa, ab, ba, bb = scores[4 * k:4 * k + 4]
        rows.append(dict(ids=pair, logp=[[aa, ab], [ba, bb]], margin_nats=(aa - ab) + (bb - ba),
                         both_prefer_own=aa > ab and bb > ba))
    return rows


def statement_inputs(texts, facts, pairs):
    """Keep questions A and B adjacent even when their evidence lines are reversed."""
    requests, keys = [], []
    for pair in pairs:
        for order in (None, pair, pair[::-1]):
            for i in pair:
                evidence = order or (i,)
                prefix = "".join(facts[j]["statement"] + "\n" for j in evidence)
                requests.append(prefix + texts[i])
                keys.append(dict(id=i, pair=pair, evidence=evidence))
    return requests, keys


def read_statements(lm, texts, facts, pairs=PAIRS):
    """Generate once per question with its own line and with both orders of a common prefix."""
    requests, keys = statement_inputs(texts, facts, pairs)
    replies = lm.first_line(requests, cap=40)
    return [dict(**row, **key, length=len(row["tokens"]) + int(row["stop"] is not None))
            for key, row in zip(keys, replies, strict=True)]


def statement_likelihoods(lm, texts, facts, pairs=PAIRS):
    """Rank the same two continuations as in the bare test on each reader prompt."""
    requests, keys = statement_inputs(texts, facts, pairs)
    gold = [facts[key["id"]]["answer"] for key in keys]
    adjacent = [(i, i + 1) for i in range(0, len(keys), 2)]
    matrices = measure(lm, requests, gold, adjacent)
    # Columns always follow pair order, never the order in which facts were supplied.
    scores = (row for matrix in matrices for row in matrix["logp"])
    return [dict(**key, logp=row) for key, row in zip(keys, scores, strict=True)]


def main():
    from experiments.matched_score import PANELS, NativeLM, prompts
    from n1stack.manifest import file_sha256
    from training.identity import atomic_json, check_arm

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--statements", action="store_true", help="Generate answers with supplied evidence")
    mode.add_argument("--statement-likelihoods", action="store_true",
                      help="Score both candidates on the identical supplied-evidence prompts")
    for name in ("arm", "stage", "l1", "panels", "compass", "facts", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    if file_sha256(args.facts) != FACTS_SHA:
        raise ValueError("Wrong fact keys or order")
    with args.facts.open(encoding="utf-8", newline="") as f:
        facts = list(csv.DictReader(f, delimiter="\t"))
    gold = [row["answer"] for row in facts]
    arm = check_arm(args.arm)
    receipt = json.loads((args.stage / "receipt.json").read_bytes())
    export = args.stage / "export/model.pt"
    if receipt["binding_sha"] != arm["binding_sha"] or file_sha256(export) != receipt["export_sha256"]:
        raise ValueError("Export does not match its receipt")
    lm = NativeLM.from_export(args.arm, args.l1, export, sys.stdin.buffer.read(), batch_size=16)
    meta = dict(run_id=arm["run_id"], step=receipt["step"], export_sha256=receipt["export_sha256"],
                tokenizer_sha256=lm.vocab.sha256, manifest_sha256=arm["resolved"]["data_sha"],
                precision="bf16", facts_sha256=FACTS_SHA, panel_sha256={k: v[2] for k, v in PANELS.items()},
                pairs=len(PAIRS))
    results = {}
    for name, field in (("primary", "reworded"), ("held", "held")):
        texts = prompts(args.panels, args.compass, name)
        if any(texts[i] != f"Question: {row[field]}\nAnswer:" for i, row in enumerate(facts)):
            raise ValueError("Gold rows and frozen questions disagree")
        if args.statement_likelihoods:
            results[name] = statement_likelihoods(lm, texts, facts)
        elif args.statements:
            results[name] = read_statements(lm, texts, facts)
        else:
            results[name] = measure(lm, texts, gold)
    if args.statement_likelihoods:
        count = sum(map(len, results.values()))
        atomic_json(args.out / "evidence.json", dict(**meta, prompts=count, continuations=2 * count, **results))
        return
    if args.statements:
        atomic_json(args.out / "reading.json", dict(**meta, cap=40, generated=sum(map(len, results.values())),
                                                   **results))
        return
    wins = sum(a["margin_nats"] > 0 and b["margin_nats"] > 0
               for a, b in zip(results["primary"], results["held"], strict=True))
    atomic_json(args.out / "swap.json", dict(**meta, correct_both_forms=wins, **results))


if __name__ == "__main__":
    main()
