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


def console_export(root, digest):
    """CPU export on the pack host. Reuse its installed calibration workflow."""
    import torch
    folder = root / "exports" / digest
    model = folder / "model.pt"
    if file_digest(model) != digest:
        raise ValueError("Transferred model differs from the receipt")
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
    env.update(CUDA_VISIBLE_DEVICES="", KERAS_BACKEND="torch", T64_GAP_NOSCORE="1",
               T64_GAP_ROOT=str(root / "packs"), T64_TREE=str(root / "tree"))
    subprocess.run(["bash", str(Path.home() / "t64/console_gap.sh"), digest, str(model)],
                   env=env, check=True)
    pack = root / "packs" / digest / "gptq_act.t64pack"
    subprocess.run([sys.executable, "-B", "-m", "trainer_core.l1.export_n1", str(model),
                    str(pack), str(folder / "model.npz"), "--commit",
                    (root / "export-revision").read_text().strip()],
                   cwd=root / "head", env=env, check=True)


def pack(receipt, model, destination):
    digest = receipt_id(receipt)
    root = Path(os.environ["N1_PACK_HOME"])
    if not root.is_absolute() or not re.fullmatch(r"[/a-zA-Z0-9_.-]+", str(root)):
        raise ValueError("Use the absolute installation directory on the pack host")
    remote = root / "exports" / digest

    def remote_call(*args):
        subprocess.run(["fleet-ssh", "flux", shlex.join(map(str, args))], check=True)

    remote_call("mkdir", "-p", remote)
    subprocess.run(["scp", str(model), f"flux:{remote}/model.pt"], check=True)
    remote_call("env", "CUDA_VISIBLE_DEVICES=", f"PYTHONPATH={root}/pkg-launch",
                root / "venv/bin/python", "-B", "-m", "training.chat_publish", root, digest)
    for suffix in ("", ".json"):
        subprocess.run(["scp", f"flux:{remote}/model.npz{suffix}", str(destination) + suffix],
                       check=True)


def score(receipt, npz, answers, out):
    digest = receipt_id(receipt)
    meta = json.loads(Path(str(npz) + ".json").read_bytes())
    if meta["checkpoint_sha256"] != digest or meta["sha256"] != file_digest(npz):
        raise ValueError("Console weights do not match this save")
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
    report = answers / label / "held/report.md"
    log = (report.parent / "mlflow.txt").read_text()
    match = re.search(r"score_log: answer_held -> run ([0-9a-f]{32}) \(linked\)", log)
    if not match or match[1] != receipt.get("mlflow_run_id", match[1]):
        raise RuntimeError(f"Held score was not linked to this save. See {report.parent / 'mlflow.txt'}")
    atomic_json(out, dict(export_sha256=digest, panel_sha256=HELD_SHA, report=str(report),
                          mlflow_run_id=match[1]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("digest")
    args = p.parse_args()
    console_export(args.root, receipt_id(dict(export_sha256=args.digest)))
