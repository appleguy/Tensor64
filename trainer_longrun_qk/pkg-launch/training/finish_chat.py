"""Handoff from paired finish scores to the existing chat study."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile

from .chat_data import HELD_SHA, file_digest
from .chat_publish import receipt_id
from .identity import atomic_json

FINISHES = ("main", "facts")
FINISH_STEP = 490_000
PACK_FILES = ("manifest.json", "planes.npy", "kind.npy")


def read_json(path):
    return json.loads(Path(path).read_bytes())


def expected_step(settings, arm):
    step = settings.get("parents", {}).get(arm, {}).get("expected_step", FINISH_STEP)
    if type(step) is not int or step <= 0:
        raise ValueError(f"{arm}: expected_step must be a positive integer")
    return step


def finish_receipt(path, step=FINISH_STEP):
    receipt = read_json(path)
    if receipt["step"] != step:
        raise ValueError(f"{path} is not a {step:,}-step finish")
    receipt_id(receipt)
    return receipt


def compare(root, destination, settings=None):
    result = {}
    for name in FINISHES:
        folder = root / name
        receipt = finish_receipt(folder / "receipt.json", expected_step(settings or {}, name))
        held = read_json(folder / "held.json")
        everyday = read_json(folder / "everyday.json")
        if (held["export_sha256"], held["panel_sha256"]) != (receipt_id(receipt), HELD_SHA):
            raise ValueError(f"{name}: held score is from another save or panel")
        if any(everyday[key] != held[key] for key in ("export_sha256", "mlflow_run_id")):
            raise ValueError(f"{name}: everyday and held scores refer to different saves")
        if (not re.fullmatch(r"[a-f0-9]{32}", held["mlflow_run_id"])
                or receipt.get("mlflow_run_id", held["mlflow_run_id"]) != held["mlflow_run_id"]):
            raise ValueError(f"{name}: score is linked to a different MLflow run")
        report = Path(held["report"])
        metrics = {k: float(v) for k, v in (line.split("=", 1) for line in
                   report.with_name("metrics.txt").read_text().splitlines())}
        result[name] = dict(held, step=receipt["step"], training_run_id=receipt["run_id"], everyday=everyday,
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
                                 step=winner.get("step", FINISH_STEP),
                                 export_sha256=winner["export_sha256"],
                                 training_run_id=winner["training_run_id"],
                                 mlflow_run_id=winner["mlflow_run_id"]))


def parent_paths(winner, settings):
    parent = settings["parents"][winner["winner"]]
    run = Path(parent["run"]).resolve()
    stage = Path(parent["save"]).resolve()
    return run, stage, stage / "export/model.pt"


def selected_parent(winner, settings):
    run, stage, model = parent_paths(winner, settings)
    step = expected_step(settings, winner["winner"])
    receipt = finish_receipt(stage / "receipt.json", step)
    if (winner.get("step", FINISH_STEP) != step
            or receipt_id(receipt) != winner["export_sha256"]
            or receipt["run_id"] != winner["training_run_id"]
            or receipt.get("mlflow_run_id", winner["mlflow_run_id"]) != winner["mlflow_run_id"]
            or not re.fullmatch(r"[a-f0-9]{32}", winner["mlflow_run_id"])
            or file_digest(run / "arm/resolved.json") != receipt["resolved_sha"]):
        raise ValueError("Selected parent step, receipt, recipe or MLflow identity changed")
    return run, stage, model


def score_known(winner, settings, destination):
    run, _, model = selected_parent(winner, settings)
    digest = winner["export_sha256"]
    if file_digest(model) != digest:
        raise ValueError("The scoring host does not have the selected export")
    home = Path(settings["known_home"])
    label = "finish-" + digest
    shared = Path(os.environ["N1_SHARED_ROOT"]).resolve(strict=True)
    known_dir = shared / "pack-study" / label / "knows"
    known_dir.mkdir(parents=True, exist_ok=True)
    link = home / "out" / label
    if link.resolve() != known_dir.resolve():
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(known_dir, target_is_directory=True)
    env = os.environ.copy()
    env.pop("KNOWS_ARGS", None)
    scored = subprocess.run(["bash", str(home / "knows.sh"), str(model), str(run), label],
                            env=env, stdout=subprocess.PIPE, text=True, check=True)
    log = scored.stdout
    match = re.search(r"score_log: taught_facts_known -> run ([0-9a-f]{32}) \(linked\)", log)
    if not match or match[1] != winner["mlflow_run_id"]:
        raise RuntimeError("Known-fact score did not link to the selected training run")
    folder = home / "out" / label
    paths = [path.resolve() for path in (folder / "knows.jsonl", folder / "friday-knows.jsonl",
             home / "friday/facts-262.jsonl", home / "friday/facts-new.jsonl")]
    if not all(path.is_file() for path in paths):
        raise FileNotFoundError("Both known-fact banks and their Friday statements are required")
    if not all(path.is_relative_to(shared) for path in paths):
        raise ValueError("Known-fact inputs must be on the shared score root")
    atomic_json(destination, dict(export_sha256=digest, mlflow_run_id=match[1],
                                 inputs=list(map(str, paths))))


def pack_study(winner, known_receipt, settings, destination):
    known_receipt = Path(known_receipt).resolve()
    known = read_json(known_receipt)
    if (known["export_sha256"], known["mlflow_run_id"]) != (
            winner["export_sha256"], winner["mlflow_run_id"]):
        raise ValueError("Known-fact results are from a different finish")
    pack = settings["pack"]
    source, candidates = Path(pack["source"]), Path(pack["candidates"])
    shared = Path(os.environ["N1_SHARED_ROOT"]).resolve(strict=True)
    remote = Path(pack["scratch"]).resolve() / ("finish-" + winner["export_sha256"])
    if not remote.is_relative_to(shared):
        raise ValueError("Pack output must be on the shared score root")
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "flux"]

    def on_flux(*argv):
        return subprocess.run([*ssh, shlex.join(map(str, argv))], check=True,
                              stdout=subprocess.PIPE, text=True).stdout

    remote.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="pack.", dir=remote))
    inputs = [Path(p).resolve(strict=True) for p in known["inputs"]]
    if len(inputs) != 4 or not all(p.is_relative_to(shared) for p in inputs):
        raise ValueError("Known-fact inputs must be on the shared score root")
    knows, friday_knows, *statements = inputs
    output = scratch / "out"
    receipt_args = []
    if "source_receipts" in pack:
        if known_receipt.is_relative_to(shared):
            receipt_args.extend(("--known-receipt", known_receipt))
        for receipt in pack["source_receipts"]:
            receipt_args.extend(("--receipt", receipt["label"], receipt["kind"], receipt["path"]))
    print(on_flux("env", "CUDA_VISIBLE_DEVICES=", pack["python"], "-I", "-B",
                  source / "code/chat_pack.py", "--in", candidates / "in", "--cands", candidates / "out",
                  "--knows", knows, "--friday-knows", friday_knows, "--friday-facts", *statements,
                  "--code", source / "code", source / "pylib", pack["megatron"],
                  "--rows", pack["rows"], "--identity", source / "in/ultra-rows.jsonl",
                  "--identity-showings", 50, "--general", *pack["general"], *receipt_args, "--out", output), end="")
    if not all((output / name).is_file() for name in PACK_FILES):
        raise FileNotFoundError("Chat pack is incomplete")
    destination = Path(destination)
    if destination.resolve() != output.resolve():
        # Snakemake creates this folder for the declared outputs; rmdir refuses one with content.
        if destination.is_dir() and not destination.is_symlink():
            destination.rmdir()
        destination.symlink_to(output, target_is_directory=True)


def write_study(winner, settings, pack, destination):
    run, stage, _ = selected_parent(winner, settings)
    atomic_json(destination, dict(parent_arm=str(run / "arm"), parent_stage=str(stage),
                                 control_run_id=winner["mlflow_run_id"], pack=str(pack.resolve()),
                                 parent_step=expected_step(settings, winner["winner"]),
                                 parent_export_sha256=winner["export_sha256"],
                                 panel=str(Path(settings["panel"]).resolve()),
                                 lr=settings["lr"], mode="full"))
