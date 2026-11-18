"""Freeze blinded story/EOS ratings inputs; score one matched seed at a time."""
import argparse
from collections import Counter
import hashlib
import json
from math import comb
from pathlib import Path
import secrets

from experiments.g2b_sft_design.templates import NAMES, load_tokenizer
from . import blind_tinystories_review as blind
from .eval_tinystories_continuation import CAP, TOKENIZER, pinned, stop_reason
from .preflight_story_comparison_panel import COUNTS

PANEL = "6e2d0507f3413fdb452fb1437cf503d87deb2104e31dd4308af78b874fa0f3ba"
PRIMARY = ("continuity", "causal_progression", "complete_ending")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def freeze_rows(panel, control, candidate, tok, secret):
    partitions = Counter(p["family"] for p in panel)
    if partitions != COUNTS:
        raise ValueError("wrong panel split")
    expected = [dict(id=r["id"], prompt=r["parts"]["prompt"])
                for r in panel if r["family"] != "retention"]
    for arm in (control, candidate):
        for r in arm:
            ids = r["ids"]
            if (not 1 <= len(ids) <= CAP
                    or any(type(i) is not int or not 0 <= i < 8192 for i in ids)
                    or any(stop_reason(i, j) for j, i in enumerate(ids[:-1], 1))
                    or stop_reason(ids[-1], len(ids)) != r["stop"]
                    or r["text"] != tok.decode([i for i in ids if i >= len(NAMES)],
                                               skip_special_tokens=True)):
                raise ValueError("invalid token, stop, or decoded text")
    packet, key = blind.blind(control, candidate, expected, secret)
    families = {r["id"]: r["family"] for r in panel}
    by_id = blind.index(key)
    for r in packet:
        k = by_id[r["id"]]
        is_eos = families[k["original_id"]] == "eos"
        r["rubric"] = ["complete_ending"] if is_eos else list(PRIMARY)
        k["panel"] = "eos" if is_eos else "coherence"
    return packet, key


def tabulate(vals):
    wins = sum(not a and b for a, b in vals)
    losses = sum(a and not b for a, b in vals)
    n = wins + losses
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)
    return dict(control=sum(a for a, _ in vals), candidate=sum(b for _, b in vals),
                wins=wins, losses=losses, ties=len(vals) - n,
                paired_delta=(wins - losses) / len(vals),
                exact_two_sided_discordant_p=p)


def score_rows(key, ratings):
    keys, reviews = map(blind.index, (key, ratings))
    if keys.keys() != reviews.keys() or Counter(k["panel"] for k in key) != {
            "coherence": 12, "eos": 12}:
        raise ValueError("incomplete ratings or wrong panel keys")
    series = {c: [] for c in (*PRIMARY, "all_three")}
    categories = ("premature_eos", "resolved_eos", "cap", "unexpected_control")
    events = {c: [] for c in categories}
    for rid, k in keys.items():
        r = reviews[rid]
        if set(r) != {"id", "A", "B"} or k["continued_side"] not in ("A", "B"):
            raise ValueError("invalid blinded rating")
        criteria = PRIMARY if k["panel"] == "coherence" else ("complete_ending",)
        if any(not isinstance(r[side], dict) or set(r[side]) != set(criteria)
               or any(type(x) is not bool for x in r[side].values()) for side in ("A", "B")):
            raise ValueError("wrong rubric or non-Boolean rating")
        a, b = (r["B"], r["A"]) if k["continued_side"] == "A" else (r["A"], r["B"])
        if k["panel"] == "coherence":
            for c in PRIMARY:
                series[c].append((a[c], b[c]))
            series["all_three"].append((all(a.values()), all(b.values())))
        else:
            pair = []
            for stop, rating in ((k["stop_parent"], a), (k["stop_continued"], b)):
                if stop not in blind.STOPS:
                    raise ValueError("invalid private stop reason")
                pair.append(("resolved_eos" if rating["complete_ending"] else "premature_eos")
                            if stop == "eos" else stop)
            for c in categories:
                events[c].append(tuple(e == c for e in pair))
    return dict(scope="single paired training seed; item-level descriptive contrasts, no promotion",
                primary_joint=tabulate(series.pop("all_three")),
                secondary={c: tabulate(v) for c, v in series.items()},
                stop={c: {k: v for k, v in tabulate(xs).items()
                          if k != "exact_two_sided_discordant_p"} for c, xs in events.items()})


def freeze(panel, control, candidate, tokenizer, out):
    pinned(panel, PANEL)
    pinned(tokenizer, TOKENIZER)
    tapes = [path.read_bytes() for path in (control, candidate)]
    generated = [[json.loads(line) for line in raw.splitlines()] for raw in tapes]
    panel_rows = blind.read(panel)
    pinned(panel, PANEL)
    rows, keys = freeze_rows(panel_rows, *generated, load_tokenizer(tokenizer),
                             secrets.token_bytes(32))
    pinned(tokenizer, TOKENIZER)
    out.mkdir(mode=0o700)
    blind.write_jsonl(out / "ratings_input.jsonl", rows, 0o600)
    blind.write_jsonl(out / "private_key.jsonl", keys, 0o600)
    receipt = dict(panel=PANEL, tokenizer=TOKENIZER, control_outputs=hashlib.sha256(tapes[0]).hexdigest(),
                   candidate_outputs=hashlib.sha256(tapes[1]).hexdigest(),
                   packet=sha(out/"ratings_input.jsonl"), key=sha(out/"private_key.jsonl"))
    (out/"receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    return sha(out/"receipt.json")


def score(out, ratings, receipt_sha256, ratings_sha256):
    pinned(out/"receipt.json", receipt_sha256)
    receipt = json.loads((out/"receipt.json").read_text())
    if (receipt["panel"], receipt["tokenizer"]) != (PANEL, TOKENIZER):
        raise ValueError("panel/tokenizer mismatch")
    for p, h in ((out/"ratings_input.jsonl", receipt["packet"]),
                 (out/"private_key.jsonl", receipt["key"]), (ratings, ratings_sha256)):
        pinned(p, h)
    return score_rows(blind.read(out/"private_key.jsonl"), blind.read(ratings)) | {
        "receipt_sha256": receipt_sha256, "ratings_sha256": ratings_sha256}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    f, s = sub.add_parser("freeze"), sub.add_parser("score")
    for parser, paths in ((f, ("panel", "control", "candidate", "tokenizer", "out")),
                          (s, ("out", "ratings"))):
        for name in paths:
            parser.add_argument(name, type=Path)
    s.add_argument("receipt_sha256")
    s.add_argument("ratings_sha256")
    a = vars(cli.parse_args())
    if a.pop("command") == "freeze":
        print(freeze(**a))
    else:
        print(json.dumps(score(**a), indent=2, sort_keys=True))
