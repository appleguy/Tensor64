"""Bind completed job 38, generate a blind packet, then score sealed ratings."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import secrets
import statistics

from experiments.g2b_sft_design.retro_run.d640 import (
    blind_tinystories_review as blind,
    eval_tinystories_continuation as e,
)
from experiments.g2b_sft_design.templates import NAMES, load_tokenizer

JOB = "38-lead-tinystories-fresh-pairs.sh"
RUNNER_SHA = "7f3a8941d80c0aaf12930a7fefd57022a94395012c883a7a486610463c049403"
CANDIDATE = "772042804308ba2c857ecebb4fff7904315d75bd009d13ac74377212c75e2a55"
CRITERIA = ("continuity", "causal_progression", "complete_ending")
RESULTS = ("parent.jsonl", "continued.jsonl", "binding.json")
PAIR_PREFIX = "/srv/wNVM/AI_Agent_Runtime/t64-d640-tinystories-pilot-20261118/fresh-story-v1/pairs/"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require_terminal(lines, log):
    job = re.escape(JOB)
    ts = r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ"
    (done,) = re.findall(rf"^({ts}) {job} rc=0$", lines, re.M)
    if sum(JOB in line for line in lines.splitlines()) != 1:
        raise ValueError("multiple job 38 terminal rows")
    (started,) = re.findall(rf"^\[({ts})\] START {job} CUDA_DEV=2$", log, re.M)
    (exited,) = re.findall(rf"^\[({ts})\] EXIT {job} rc=0$", log, re.M)
    interval = (datetime.fromisoformat(done) - datetime.fromisoformat(exited)).total_seconds()
    if (started >= exited or not 0 <= interval <= 2
            or len(re.findall(rf"^\[.*\] (?:START|EXIT) {job} ", log, re.M)) != 2
            or log.splitlines().count("CUDA exact dot canary pass") != 1):
        raise ValueError("invalid runner start, terminal or CUDA arithmetic canary")
    return done


def check_pair_listing(run):
    listing = (run/"pairs.sha256").read_text().splitlines()
    want = [f"{sha(run/name)}  {PAIR_PREFIX}{name}" for name in RESULTS]
    if listing != want:
        raise ValueError("generated output differs from the terminal pair listing")


def verify_answers(out, panel, tok):
    if len(out) != 12 or len(panel) != 12:
        raise ValueError("wrong number of authored outputs")
    for a, p in zip(out, panel, strict=True):
        if (a["id"], a["prompt"]) != (p["id"], p["prompt"]):
            raise ValueError("generated IDs or opening order differ")
        ids = a["ids"]
        if (not 1 <= len(ids) <= e.CAP or any(type(i) is not int or not 0 <= i < 8192 for i in ids)
                or any(e.stop_reason(i, j) for j, i in enumerate(ids[:-1], 1))
                or a["stop"] not in blind.STOPS
                or e.stop_reason(ids[-1], len(ids)) != a["stop"]):
            raise ValueError("invalid emitted token/stop tape")
        if a["text"] != tok.decode([i for i in ids if i >= len(NAMES)], skip_special_tokens=True):
            raise ValueError("answer text does not match emitted IDs")
    return out


def freeze(run, terminal, log, runner, tokenizer, panel, out):
    done = require_terminal(terminal.read_text(), log.read_text())
    for path, pin in ((runner, RUNNER_SHA), (tokenizer, e.TOKENIZER), (panel, e.FRESH_PANEL)):
        e.pinned(path, pin)
    check_pair_listing(run)
    expected = dict(parent=e.PARENT, continued=CANDIDATE, panel=e.FRESH_PANEL, validation=None,
                    source_scope="newly authored; not certified against original pretraining",
                    tokenizer=e.TOKENIZER, rotary_asset=e.ROPE_SOURCE, ctx=e.CTX, cap=e.CAP,
                    batch=e.BATCH, sampler="t75", mode="D640 shared-C Q15 diagnostic, not packed-C parity")
    if json.loads((run/"binding.json").read_text()) != expected:
        raise ValueError("unexpected model/panel/sampler binding")
    tok = load_tokenizer(tokenizer)
    panel_rows = blind.read(panel)
    e.authored_prefixes(panel_rows, tok)
    old, new = [verify_answers(blind.read(run/name), panel_rows, tok) for name in RESULTS[:2]]
    questions, key = blind.blind(old, new, panel_rows, secrets.token_bytes(32))
    previous, continued = map(blind.index, (old, new))
    for row in key:
        rid = row["original_id"]
        row["parent_tokens"] = len(previous[rid]["ids"])
        row["continued_tokens"] = len(continued[rid]["ids"])
    out.mkdir(mode=0o700)
    blind.write_jsonl(out/"questions.jsonl", questions, 0o600)
    blind.write_jsonl(out/"key.jsonl", key, 0o600)
    rec = dict(job=JOB, terminal=done, parent=e.PARENT, candidate=CANDIDATE, panel=e.FRESH_PANEL,
               runner=RUNNER_SHA, log=sha(log), terminal_receipt=sha(terminal),
               input_sha256={name:sha(run/name) for name in (*RESULTS, "pairs.sha256")},
               questions_sha256=sha(out/"questions.jsonl"), key_sha256=sha(out/"key.jsonl"),
               rubric=list(CRITERIA))
    (out/"receipt.json").write_text(json.dumps(rec, indent=2, sort_keys=True)+"\n")


def score(out, ratings, ratings_sha256):
    rec = json.loads((out/"receipt.json").read_text())
    if rec["rubric"] != list(CRITERIA) or rec["panel"] != e.FRESH_PANEL or rec["runner"] != RUNNER_SHA:
        raise ValueError("unexpected review receipt")
    for path, pin in ((out/"questions.jsonl", rec["questions_sha256"]),
                      (out/"key.jsonl", rec["key_sha256"]), (ratings, ratings_sha256)):
        e.pinned(path, pin)
    key = blind.read(out/"key.jsonl")
    if len(key) != 12:
        raise ValueError("wrong key length")
    report = blind.summarize(key, blind.read(ratings), criteria=CRITERIA, joint="all_three")
    report.update(token_medians={arm:statistics.median(k[arm+"_tokens"] for k in key)
                                 for arm in ("parent", "continued")},
                  receipt_sha256=sha(out/"receipt.json"), ratings_sha256=ratings_sha256)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    make = commands.add_parser("freeze")
    for name in ("run", "terminal", "log", "runner", "tokenizer", "panel", "out"):
        make.add_argument(name, type=Path)
    review = commands.add_parser("score")
    for name in ("out", "ratings"):
        review.add_argument(name, type=Path)
    review.add_argument("ratings_sha256")
    args = vars(cli.parse_args())
    if args.pop("command") == "freeze":
        freeze(**args)
    else:
        print(json.dumps(score(**args), indent=2, sort_keys=True))
