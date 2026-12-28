"""Read-only T1 answer swaps on the two fixed 1132 wordings."""
import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path
from statistics import mean, median
import subprocess
from types import ModuleType

import torch
from tokenizers import Tokenizer


READER = "625c8a56ad27cb631a858579f59f04110aaf0c234ff7d52ebebb4ce6672d3f3b"
ENGINE = "05367a9b33d7b11d573de7694b66abc797bdb1c529664215fba9c4afa5c8000f"
STEPS = (6144, 8192)


class T1:
    """Supply native causal logits to 1132's unchanged answer-tail scorer."""

    def __init__(self, net):
        self.net = net
        self.embed = net.model.embed_tokens

    def __call__(self, ids, *, pkm):
        if pkm:
            raise ValueError("Unexpected memory option")
        return (self.net(ids, use_cache=False).logits,)


def classify(row):
    (aa, ab), (ba, bb) = row["logp"]
    # Signed preference for answer A in both questions. A constant answer
    # advantage cancels when subtracting the second preference from the first.
    x, y = aa - ab, ba - bb
    raw = "tie" if not x or not y else (
        "own" if x > 0 > y else "swapped" if x < 0 < y else "same_a" if x > 0 else "same_b")
    return dict(raw=raw, prefer_a_nats=[x, y], common_nats=(x+y)/2,
                joint="positive" if x > y else "negative" if x < y else "tie")


def describe(rows):
    for row in rows:
        row.update(classify(row))
    margins = [row["margin_nats"] for row in rows]
    counts = Counter(row["raw"] for row in rows)
    return dict(raw={k: counts[k] for k in ("own", "swapped", "same_a", "same_b", "tie")},
                same_favorite=counts["same_a"] + counts["same_b"],
                raw_tied_questions=sum(v == 0 for row in rows for v in row["prefer_a_nats"]),
                joint={k: sum(row["joint"] == k for row in rows) for k in ("positive", "negative", "tie")},
                mean_nats=mean(margins), median_nats=median(margins),
                median_abs_common_nats=median(abs(row["common_nats"]) for row in rows))


def compare(left, right):
    movement = Counter()
    delta = []
    ids = {k: [] for k in ("to_positive", "to_negative", "joint_tie", "to_own", "from_own", "question_tie")}
    for before, after in zip(left, right, strict=True):
        pair = before["ids"]
        if pair != after["ids"]:
            raise ValueError("Mismatched pair")
        a, b = before["margin_nats"], after["margin_nats"]
        delta.append(b - a)
        movement["up" if b > a else "down" if b < a else "equal"] += 1
        if not a or not b:
            ids["joint_tie"].append(pair)
        elif a*b < 0:
            ids["to_positive" if b > 0 else "to_negative"].append(pair)
        for i, (x, y) in enumerate(zip(before["prefer_a_nats"], after["prefer_a_nats"], strict=True)):
            if not x or not y:
                ids["question_tie"].append(pair[i])
            elif x*y < 0:
                ids["to_own" if (y > 0) == (i == 0) else "from_own"].append(pair[i])
    return dict(ids=ids, counts={k: len(v) for k, v in ids.items()},
                movement={k: movement[k] for k in ("up", "down", "equal")},
                mean_delta_nats=mean(delta), median_delta_nats=median(delta))


def score_step(path, step, engine, reader, tok, measure, facts):
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    recipe = state["recipe"]
    if (state["step"] != step or recipe["name"] != "T1" or recipe["origin"] != "random"
            or recipe["engine"] != ENGINE or recipe["tokenizer"] != reader.PYRA
            or recipe["vocab_size"] != 16384 or recipe["study"] != "t1.pretraining.compass"):
        raise ValueError("Wrong T1 checkpoint")
    model = engine.build(False, "cuda", vocab_size=16384, bos_token_id=None).eval()
    model.config.pad_token_id = 0
    model.load_state_dict(state["model"], strict=True)
    adapter = reader.Reader(T1(model), tok, False)
    rows = reader.score(adapter, measure, facts)
    summary = reader.summarize(rows)
    forms = {key: describe(group) for key, group in rows.items()}
    return dict(revision=state["revision"], step=step, longest=adapter.longest,
                rows=rows, summary=summary, forms=forms)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    for key in ("reader", "engine", "facts", "measure", "pyra", "root", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    source = args.reader.read_bytes()
    if subprocess.check_output(["zhash", "-"], input=source).decode().split()[0] != READER:
        raise ValueError("Wrong 1132 reader")
    reader = ModuleType("haidass_association")
    exec(compile(source, reader.__name__, "exec"), reader.__dict__)
    engine = reader.module(args.engine, "v6_throughput", ENGINE)
    measure = reader.module(args.measure, "fact_assignment", reader.MEASURE)
    tsv = reader.checked(args.facts.read_bytes(), measure.FACTS_SHA).decode()
    facts = list(csv.DictReader(io.StringIO(tsv, newline=""), delimiter="\t"))
    tok = Tokenizer.from_str(reader.checked(args.pyra.read_bytes(), reader.PYRA).decode())
    result = {}
    for step in STEPS:
        arm = score_step(args.root / f"step-{step:06d}.pt", step, engine, reader, tok, measure, facts)
        result[step] = arm
        print(step, arm["forms"], flush=True)
    a, b = [result[step] for step in STEPS]
    report = dict(steps=result, reader=READER, engine=ENGINE, measure=reader.MEASURE, pyra=reader.PYRA,
                  facts=measure.FACTS_SHA, pairs=len(measure.PAIRS), total_limit=128,
                  precision="BF16 autocast, FP32 log-softmax",
                  flips=reader.flips(a["summary"], b["summary"]),
                  changes={k: compare(a["rows"][k], b["rows"][k]) for k in reader.FORMS})
    with args.output.open("x") as f:
        json.dump(report, f, allow_nan=False)


if __name__ == "__main__":
    main()
