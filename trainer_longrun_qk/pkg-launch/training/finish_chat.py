"""Handoff from paired finish scores to the existing chat study."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shlex
import subprocess

from .chat_data import HELD_SHA, file_digest
from .chat_publish import receipt_id
from .identity import atomic_json

FINISHES = ("main", "facts")
FINISH_STEP = 490_000
PACK_FILES = ("manifest.json", "planes.npy", "kind.npy")


def read_json(path):
    return json.loads(Path(path).read_bytes())


def finish_receipt(path):
    receipt = read_json(path)
    if receipt["step"] != FINISH_STEP:
        raise ValueError(f"{path} is not a {FINISH_STEP:,}-step finish")
    receipt_id(receipt)
    return receipt


def compare(root, destination):
    result = {}
    for name in FINISHES:
        folder = root / name
        receipt = finish_receipt(folder / "receipt.json")
        held = read_json(folder / "held.json")
        everyday = read_json(folder / "everyday.json")
        if (held["export_sha256"], held["panel_sha256"]) != (receipt_id(receipt), HELD_SHA):
            raise ValueError(f"{name}: held score is from another save or panel")
        if any(everyday[key] != held[key] for key in ("export_sha256", "mlflow_run_id")):
            raise ValueError(f"{name}: everyday and held scores refer to different saves")
        report = Path(held["report"])
        metrics = {k: float(v) for k, v in (line.split("=", 1) for line in
                   report.with_name("metrics.txt").read_text().splitlines())}
        result[name] = dict(held, training_run_id=receipt["run_id"], everyday=everyday,
                            metrics=metrics, net_points={
                                key: metrics[f"{key}.own_right"] - metrics[f"{key}.other_reply_right"]
                                for key in ("zsre", "games", "friday", "untaught")})
    atomic_json(destination, result)


def select(comparison, choice, destination):
    evidence = read_json(comparison)
    decision = read_json(choice)
    exports = {name: evidence[name]["export_sha256"] for name in FINISHES}
    parent = decision["winner"]
    if (parent not in FINISHES or decision["exports"] != exports
            or not decision["reason"].strip()):
        raise ValueError("Record the choice and reason for these two compared exports")
    winner = evidence[parent]
    atomic_json(destination, dict(winner=parent, reason=decision["reason"], exports=exports,
                                 export_sha256=winner["export_sha256"],
                                 training_run_id=winner["training_run_id"],
                                 mlflow_run_id=winner["mlflow_run_id"]))


def parent_paths(winner, settings):
    parent = settings["parents"][winner["winner"]]
    run = Path(parent["run"]).resolve()
    stage = Path(parent["save"]).resolve()
    return run, stage, stage / "export/model.pt"


def score_known(winner, settings, destination):
    run, stage, model = parent_paths(winner, settings)
    receipt = finish_receipt(stage / "receipt.json")
    digest = winner["export_sha256"]
    if (receipt_id(receipt) != digest or receipt["run_id"] != winner["training_run_id"]
            or file_digest(model) != digest):
        raise ValueError("The scoring host does not have the selected export")
    home = Path(settings["known_home"])
    label = "finish-" + digest
    env = os.environ.copy()
    env.pop("KNOWS_ARGS", None)
    scored = subprocess.run(["bash", str(home / "knows.sh"), str(model), str(run), label],
                            env=env, stdout=subprocess.PIPE, text=True, check=True)
    log = scored.stdout
    match = re.search(r"score_log: taught_facts_known -> run ([0-9a-f]{32}) \(linked\)", log)
    if not match or match[1] != winner["mlflow_run_id"]:
        raise RuntimeError("Known-fact score did not link to the selected training run")
    folder = home / "out" / label
    paths = [folder / "knows.jsonl", folder / "friday-knows.jsonl",
             home / "friday/facts-262.jsonl", home / "friday/facts-new.jsonl"]
    if not all(path.is_file() for path in paths):
        raise FileNotFoundError("Both known-fact banks and their Friday statements are required")
    atomic_json(destination, dict(export_sha256=digest, mlflow_run_id=match[1],
                                 inputs=list(map(str, paths))))


def pack_study(winner, known, settings, destination):
    if (known["export_sha256"], known["mlflow_run_id"]) != (
            winner["export_sha256"], winner["mlflow_run_id"]):
        raise ValueError("Known-fact results are from a different finish")
    pack = settings["pack"]
    source, candidates = Path(pack["source"]), Path(pack["candidates"])
    remote = Path(pack["scratch"]) / ("finish-" + winner["export_sha256"])
    # Each run finds a fresh output directory even if a previous transfer failed.
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "flux"]

    def on_flux(*argv):
        return subprocess.run([*ssh, shlex.join(map(str, argv))], check=True,
                              stdout=subprocess.PIPE, text=True).stdout

    on_flux("mkdir", "-p", remote)
    scratch = Path(on_flux("mktemp", "-d", remote / "pack.XXXXXXXX").strip())
    if scratch.parent != remote or not re.fullmatch(r"[/a-zA-Z0-9_.-]+", str(scratch)):
        raise ValueError("Unexpected pack staging directory")
    inputs = [Path(p) for p in known["inputs"]]
    subprocess.run(["scp", "-B", *map(str, inputs), f"flux:{scratch}/"], check=True)
    knows, friday_knows, *statements = (scratch / p.name for p in inputs)
    output = scratch / "out"
    print(on_flux("env", "CUDA_VISIBLE_DEVICES=", pack["python"], "-I", "-B",
                  source / "code/chat_pack.py", "--in", candidates / "in", "--cands", candidates / "out",
                  "--knows", knows, "--friday-knows", friday_knows, "--friday-facts", *statements,
                  "--code", source / "code", source / "pylib", pack["megatron"],
                  "--rows", pack["rows"], "--identity", source / "in/ultra-rows.jsonl",
                  "--identity-showings", 50, "--general", *pack["general"], "--out", output), end="")
    destination.mkdir(parents=True, exist_ok=True)
    subprocess.run(["scp", "-B", *(f"flux:{output / name}" for name in PACK_FILES),
                    str(destination)], check=True)


def write_study(winner, settings, pack, destination):
    run, stage, _ = parent_paths(winner, settings)
    atomic_json(destination, dict(parent_arm=str(run / "arm"), parent_stage=str(stage),
                                 control_run_id=winner["mlflow_run_id"], pack=str(pack.resolve()),
                                 panel=str(Path(settings["panel"]).resolve()),
                                 lr=settings["lr"], mode="full"))
