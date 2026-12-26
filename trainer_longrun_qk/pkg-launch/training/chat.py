"""One resolved post-training study. The second save resumes only the first chat save."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re

from . import fit, mlflow_hook
from .chat_data import CONTEXT, HELD_SHA, ROWS, file_digest, read_pack
from .trace import bind as bind_trace
from .identity import atomic_json, atomic_write, check_arm, run_id_of, sha256_bytes
from n1stack.graph import GEOMETRY, render

PACKAGE = Path(__file__).resolve().parents[1]
L1 = PACKAGE.parent / "work/trainer_core/l1"


@dataclass(frozen=True)
class Study:
    parent_arm: str
    parent_stage: str
    control_run_id: str
    pack: str
    panel: str
    lr: float
    mode: str
    parent_step: int | None = None
    parent_export_sha256: str | None = None

    def __post_init__(self):
        if self.mode not in ("rehearsal", "full") or type(self.lr) not in (int, float) or not (
                math.isfinite(self.lr) and self.lr > 0):
            raise ValueError("Specify rehearsal or full and a positive learning rate")
        if not re.fullmatch("[0-9a-f]{32}", self.control_run_id):
            raise ValueError("Use the unchanged parent's MLflow run ID")
        if (self.parent_step is not None or self.parent_export_sha256 is not None) and (
                type(self.parent_step) is not int or self.parent_step <= 0
                or not isinstance(self.parent_export_sha256, str)
                or not re.fullmatch("[0-9a-f]{64}", self.parent_export_sha256)):
            raise ValueError("Pin both the selected parent step and export digest")

    @property
    def export(self):
        return Path(self.parent_stage) / "export/model.pt"


@dataclass
class Chat:
    run_id: str
    facts: dict
    rows: object
    study: Study
    parent: dict

    def initialize(self, model):
        import torch
        snapshot = torch.load(self.study.export, map_location="cpu", weights_only=True, mmap=True)
        if (snapshot["run_id"] != self.parent["run_id"]
                or snapshot["progress"][1] != self.parent["step"]):
            raise ValueError("Parent export does not describe the selected save")
        model.load_state_dict(snapshot["model"], strict=True)


def recipe(study, parent, receipt, facts, steps, panel_sha):
    cfg = parent["resolved"]
    if (receipt["run_id"], receipt["binding_sha"]) != (parent["run_id"], parent["binding_sha"]):
        raise ValueError("Selected save does not belong to this parent arm")
    if study.parent_step is not None and (receipt["step"], receipt["export_sha256"]) != (
            study.parent_step, study.parent_export_sha256):
        raise ValueError("Selected parent save changed")
    # BlockMask is not a Keras tensor. Keep compiled visits, ragged experts and
    # compiled tails, and use R1's ordinary tensor attention mask for chat.
    env = dict(cfg["env"], T64_FLEX_ATTN="0", T64_ROUTE_ALL="1", T64_COMPILE_ROUTE="1",
               T64_COMPILE_VISIT="1", T64_COMPILE_TAIL="1")
    arm = "chat" + env["T64_TOPK"]
    shape = tuple(int(env["T64_" + k]) for k in ("EXPERTS", "TOPK", "EXPERT_HIDDEN", "SHARED_FFN"))
    if (arm not in ("chat16", "chat8") or shape != GEOMETRY[arm]
            or env.get("T64_ATTN_GATE", "none") != "none"
            or int(env["T64_HYBRID_SHARED"]) != shape[2] // 2
            or int(env["T64_CONTEXT"]) != CONTEXT or int(env["T64_GLOBAL_ROWS"]) != ROWS):
        raise ValueError("Unsupported chat parent geometry")
    graph = render(arm).encode()
    resolved = dict(
        study="n1-chat", arm=arm, variant="ce", graph_id=arm, graph_sha=sha256_bytes(graph),
        commit=cfg["commit"], model=cfg["model"], seed=cfg["seed"], env=env,
        updates=steps*2, looks=[steps, steps*2],
        role="diagnostic" if study.mode == "rehearsal" else "treatment",
        comparison="chat-" + study.mode, control_run_id=study.control_run_id,
        continuation=dict(parent_sha256=receipt["export_sha256"], parent_step=receipt["step"],
                          parent_run_id=parent["run_id"]),
        execution=dict(cfg["execution"], world=1, checkpoint_every=steps),
        optimizer=dict(name=cfg["optimizer"]["name"], lr=study.lr, schedule="constant",
                       start_step=1, warmup=0),
        data_sha=facts["manifest_sha"],
        data=dict(packing="qa-reply-stop-v1", context=CONTEXT, global_rows=ROWS,
                  micro_rows=int(env["T64_MICRO_ROWS"]), panel_sha256=panel_sha, **facts))
    resolved["run_id"] = run_id_of(resolved)
    return graph, resolved


def prepare(study: Study, root: Path):
    import numpy as np
    os.environ["KERAS_BACKEND"] = "torch"
    parent = check_arm(Path(study.parent_arm))
    receipt = json.loads((Path(study.parent_stage) / "receipt.json").read_bytes())
    if file_digest(study.export) != receipt["export_sha256"]:
        raise ValueError("Wrong parent export")
    if file_digest(Path(study.panel)) != HELD_SHA:
        raise ValueError("Use the frozen held/items.json including its fixed partners")
    rows, facts = read_pack(Path(study.pack), study.mode)
    steps = 1 if study.mode == "rehearsal" else len(rows) // ROWS
    graph, resolved = recipe(study, parent, receipt, facts, steps, HELD_SHA)
    arm = root / "arm"
    if (arm / "resolved.json").exists():
        check_arm(arm, resolved["run_id"])
    else:
        atomic_write(arm / "model.keras.json", graph)
        atomic_json(arm / "resolved.json", resolved)
    # The rehearsal reload must consume the NEXT batch. Full passes visit every row once.
    stream = rows[:2 * ROWS] if study.mode == "rehearsal" else np.concatenate((rows, rows))
    return Chat(resolved["run_id"], facts, stream, study, receipt), steps


def run(study, root, number):
    chat, steps = prepare(study, root)
    stop = steps * number
    out = root / f"pass{number}"
    done = out / "receipt.json"
    if done.exists():
        receipt = json.loads(done.read_bytes())
    else:
        argv = ["--arm-dir", str(root / "arm"), "--output", str(out), "--l1", str(L1),
                "--data", study.pack, "--stop-after", str(stop), "--expect-run-id", chat.run_id]
        if number == 2:
            previous = root / "pass1"
            first = json.loads((previous / "receipt.json").read_bytes())
            if first["run_id"] != chat.run_id or first["step"] != steps:
                raise ValueError("Pass one does not match the study")
            if not (out / "steps.jsonl").exists() or (out / "steps.parent.json").exists():
                bind_trace(out / "steps.jsonl", previous / "steps.jsonl", steps)
            argv.extend(["--resume", first["lightning_ckpt"]])
        for tag in ("ROLE", "COMPARISON", "CONTROL_RUN_ID"):
            os.environ.pop("TENSOR64_" + tag, None)
        receipt = fit.run(fit.parser().parse_args(argv), chat=chat)
    if (receipt["run_id"] != chat.run_id or receipt["step"] != stop
            or receipt["export_sha256"] != file_digest(out / "export/model.pt")):
        raise ValueError("Save differs from the requested chat stage")
    if (out / mlflow_hook.MARKER).exists() and not mlflow_hook.recover(out):
        raise RuntimeError("Chat already trained. Replay training.mlflow_hook on the output directory")
    atomic_json(out / "tracked.json", {k: receipt[k] for k in (
        "run_id", "step", "mlflow_run_id", "export_sha256", "panel_sha256")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("number", type=int, choices=(1, 2))
    args = parser.parse_args()
    run(Study(**json.loads(args.study.read_bytes())), Path.cwd(), args.number)
