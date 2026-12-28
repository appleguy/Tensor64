"""Publish one saved model through the shared console exporter and held scorer."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

from .chat_data import HELD_SHA, file_digest
from .identity import atomic_json


def receipt_id(receipt):
    if receipt.get("panel_sha256", HELD_SHA) != HELD_SHA:
        raise ValueError("Chat save refers to another panel")
    digest = receipt["export_sha256"]
    if not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("Expected the model.pt digest from a training receipt")
    return digest


def console_export(root, digest, model=None, output=None, pack_root=None):
    """CPU export on the pack host. Reuse its installed calibration workflow."""
    import torch
    folder = root / "exports" / digest
    model = Path(model) if model is not None else folder / "model.pt"
    output = Path(output) if output is not None else folder / "model.npz"
    if file_digest(model) != digest:
        raise ValueError("Model differs from the receipt")
    saved = torch.load(model, map_location="cpu", weights_only=True, mmap=True)
    # Only shape parameters belong in the exporter. Never inherit a trainer's commands.
    shape = ("EXPERTS", "EXPERT_HIDDEN", "HYBRID_SHARED", "TOPK", "EXPERT_GAIN",
             "SHARED_FFN", "QK_NORM", "ENGRAM_O3_BITS", "ENGRAM_O4_BITS")
    env = {k: v for k, v in os.environ.items() if not k.startswith("T64_")}
    for name in shape:
        key = "T64_" + name
        env[key] = saved["env"][key]
        if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", env[key]):
            raise ValueError(f"Invalid export dimension {key}")
    # The gate is part of the model. Training layouts, caches and optimizer
    # switches are not. Both calibration and conversion need the same geometry.
    gate = saved["env"].get("T64_ATTN_GATE", "")
    has_gate = any(k.endswith(".attention.gate_weight") for k in saved["model"])
    if gate not in ("", "none", "head") or has_gate != (gate == "head"):
        raise ValueError("Attention gate setting disagrees with checkpoint weights")
    if has_gate:
        start = saved["env"].get("T64_ATTN_GATE_START")
        if start not in ("fresh", "graft"):
            raise ValueError("Expected fresh or graft attention gate initialization")
        env.update(T64_ATTN_GATE=gate, T64_ATTN_GATE_START=start)
    packs = Path(pack_root) if pack_root is not None else root / "packs"
    env.update(CUDA_VISIBLE_DEVICES="", KERAS_BACKEND="torch", T64_GAP_NOSCORE="1", T64_CONTEXT="128",
               T64_CALIB_SELECTIVE="0",
               T64_GAP_ROOT=str(packs), T64_TREE=str(root / "tree"))
    subprocess.run(["bash", str(Path.home() / "t64/console_gap.sh"), digest, str(model)],
                   env=env, check=True)
    pack = packs / digest / "gptq_act.t64pack"
    subprocess.run([sys.executable, "-B", "-m", "trainer_core.l1.export_n1", str(model),
                    str(pack), str(output), "--commit",
                    (root / "export-revision").read_text().strip()],
                   cwd=root / "head", env=env, check=True)


def pack(receipt, model, destination):
    digest = receipt_id(receipt)
    root = Path(os.environ["N1_PACK_HOME"])
    if not root.is_absolute() or not re.fullmatch(r"[/a-zA-Z0-9_.-]+", str(root)):
        raise ValueError("Use the absolute installation directory on the pack host")
    shared = Path(os.environ["N1_SHARED_ROOT"]).resolve(strict=True)
    model = Path(model).resolve(strict=True)
    if not model.is_relative_to(shared):
        raise ValueError("Model must be on the shared score root")
    if file_digest(model) != digest:
        raise ValueError("Model differs from the receipt")
    output = model.parent.parent / "model.npz"
    if not output.is_relative_to(shared):
        raise ValueError("Export directory must be inside the shared score root")

    def remote_call(*args):
        subprocess.run(["fleet-ssh", "flux", shlex.join(map(str, args))], check=True)

    remote_call("env", "CUDA_VISIBLE_DEVICES=", f"PYTHONPATH={root}/pkg-launch",
                root / "venv/bin/python", "-B", "-m", "training.chat_publish", root, digest,
                "--model", model, "--output", output, "--pack-root", shared / "pack-home/packs")
    for suffix in ("", ".json"):
        source = Path(str(output) + suffix)
        if not source.is_file():
            raise FileNotFoundError(source)
        link = Path(str(destination) + suffix)
        if link.resolve() == source.resolve():
            continue
        link.symlink_to(source)


def console_digests(receipt, npz):
    digest = receipt_id(receipt)
    meta = json.loads(Path(str(npz) + ".json").read_bytes())
    npz_digest = file_digest(npz)
    if meta["checkpoint_sha256"] != digest or meta["sha256"] != npz_digest:
        raise ValueError("Console weights do not match this save")
    return digest, npz_digest


def score(receipt, npz, answers, out):
    digest, _ = console_digests(receipt, npz)
    panel = answers / "held/items.json"
    if file_digest(panel) != HELD_SHA:
        raise ValueError("Wrong held items or partners")
    manifest = json.loads((answers / "held/manifest.json").read_bytes())
    if (file_digest(answers / "held/rows/genevery.txt") != manifest["genevery.txt"]
            or manifest["genevery.txt"] != "104b80cd4d6cf56cce7c09111a00e484bf4f7ee07fde5e061d3cc9af3ad34b1b"
            or manifest["pieces"] != 40):
        raise ValueError("Scorer prompts differ from the held manifest")
    label = "chat-" + digest[:20]
    env = dict(os.environ, NAME="held")
    env.pop("VARIANT", None)
    # long.sh also calls the shared MLflow score logger by model.pt digest.
    subprocess.run(["bash", str(answers / "long.sh"), str(npz.resolve()), label],
                   env=env, check=True)
    report = Path(os.environ.get("ANSWERS_OUTPUT_ROOT", answers)) / label / "held/report.md"
    log = (report.parent / "mlflow.txt").read_text()
    match = re.search(r"score_log: answer_held -> run ([0-9a-f]{32}) \(linked\)", log)
    if not match or match[1] != receipt.get("mlflow_run_id", match[1]):
        raise RuntimeError(f"Held score was not linked to this save. See {report.parent / 'mlflow.txt'}")
    atomic_json(out, dict(export_sha256=digest, panel_sha256=HELD_SHA, report=str(report),
                          mlflow_run_id=match[1]))


EVERYDAY_SCORES = {"q98": "console_q98", "long": "answer_long", "reword": "reword200",
                   "control": "answer_control"}


def everyday_inputs(answers):
    return [answers / "answers.sh", answers.parent / "facts-levers-20261222/everyday.tsv",
            *[answers.parent / "wed-compare-20261223/rows" / name for name in
              ("every.npy", "every-null.npy", "genevery.txt")],
            answers / "long/rows/genevery.txt", answers / "long/manifest.json"]


def linked_everyday(folder, run_id, npz_digest, prompts):
    """Match the console bytes, fixed prompts and successful logs of an answer suite."""
    if not (folder / "SUMMARY.md").is_file():
        return False
    for part, score_set in EVERYDAY_SCORES.items():
        result = folder / part
        try:
            log = (result / "mlflow.txt").read_text()
            inputs = (result / "INPUTS.txt").read_text()
            manifest = json.loads((result / "manifest.json").read_bytes())
        except (FileNotFoundError, json.JSONDecodeError):
            return False
        if (f"score_log: {score_set} -> run {run_id} (linked)" not in log
                or not re.search(rf"^{npz_digest}\s+.+\.npz$", inputs, re.MULTILINE)
                or any(manifest.get(key) != value for key, value in prompts.get(part, {}).items())
                or not all((result / name).is_file() for name in ("metrics.txt", "report.md"))):
            return False
    return True


def score_everyday(held, npz, answers, out):
    digest, npz_digest = console_digests(held, npz)
    run_id = held["mlflow_run_id"]
    q98 = answers.parent / "wed-compare-20261223/rows"
    prompts = {"q98": {name: file_digest(q98 / name) for name in
                       ("every.npy", "every-null.npy", "genevery.txt")},
               "long": {"genevery.txt": file_digest(answers / "long/rows/genevery.txt")}}
    long_manifest = json.loads((answers / "long/manifest.json").read_bytes())
    if long_manifest != dict(prompts["long"], pieces=40):
        raise ValueError("Expected the fixed 40-piece everyday prompts")
    label = "chat-" + digest[:20]
    output_root = Path(os.environ.get("ANSWERS_OUTPUT_ROOT", answers))
    folder = next((path.parent for path in sorted(output_root.glob("*/SUMMARY.md"))
                   if linked_everyday(path.parent, run_id, npz_digest, prompts)), None)
    if folder is None:
        env = {name: value for name, value in os.environ.items() if name not in
               ("NAME", "VARIANT", "ROWDIR", "GENFILE", "SET", "ITEMSF", "MAN", "FACTS")}
        env.pop("FIXED_HELD", None)
        env["ANSWERS_RUN_ID"] = run_id
        subprocess.run(["bash", str(answers / "answers.sh"), str(npz.resolve()), label],
                       env=env, check=True)
        folder = output_root / label
        if not linked_everyday(folder, run_id, npz_digest, prompts):
            raise RuntimeError(f"Everyday suite is incomplete or linked to another export: {folder}")

    def metrics(part, prefix):
        pairs = (line.split("=", 1) for line in (folder / part / "metrics.txt").read_text().splitlines())
        return {key: float(value) for key, value in pairs if key.startswith(prefix)}

    atomic_json(out, dict(export_sha256=digest, npz_sha256=npz_digest, mlflow_run_id=run_id,
                          summary=str(folder / "SUMMARY.md"), q98_report=str(folder / "q98/report.md"),
                          long_report=str(folder / "long/report.md"),
                          long_replies=str(folder / "long/genevery"),
                          q98_metrics=metrics("q98", "plain."), long_metrics=metrics("long", "everyday.")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("digest")
    p.add_argument("--model", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--pack-root", type=Path)
    args = p.parse_args()
    console_export(args.root, receipt_id(dict(export_sha256=args.digest)), args.model, args.output,
                   args.pack_root)
