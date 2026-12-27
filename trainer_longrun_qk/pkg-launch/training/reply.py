"""One weights-only S1 finish on the existing screened QA2 planes."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path

import numpy as np

from . import fit
from .chat import Chat
from .chat_data import CONTEXT, ROWS, file_digest
from .identity import atomic_json, check_arm, run_id_of


@dataclass(frozen=True)
class Study:
    parent: str
    parent_export_sha256: str
    parent_mlflow_run_id: str
    pack: str
    overlay_sha256: str
    prompt_weight: int
    panel_id: str
    scorer_id: str
    alternate_prompts_sha256: str
    updates: int = 96

    @property
    def export(self):
        return Path(self.parent) / "run/train32768/export/model.pt"


def read_rows(study: Study):
    """Consume the physical rows once. The old positions address a different web run."""
    folder = Path(study.pack)
    manifest = folder / "overlay.json"
    if file_digest(manifest) != study.overlay_sha256:
        raise ValueError("Wrong screened QA2 manifest")
    record = json.loads(manifest.read_bytes())
    splice = folder / "splice.json"
    if file_digest(splice) != record["splice_sha256"]:
        raise ValueError("Wrong QA2 splice identity")
    meta = json.loads(splice.read_bytes())
    source = folder / "planes.npy"
    if file_digest(source) != meta["overlay_sha256"]:
        raise ValueError("Wrong QA2 planes")
    stats = record["sources"]["qa"]["whole"]
    planes = np.load(source, mmap_mode="r", allow_pickle=False)
    n = stats["rows"]
    if (planes.shape != (n, 5, CONTEXT) or planes.dtype != np.int16 or n <= 0
            or not stats.get("selected_ids_sha256") or stats["prompt_kept"]):
        raise ValueError("Expected screened, reply-masked QA2 rows")
    x, y, seg, _, mask = planes.transpose(1, 0, 2)
    live = x != 0
    if (not np.array_equal(seg >= 0, live) or not np.isin(mask, (0, 1)).all()
            or mask[~live].any() or not mask[live & (y == 0)].all()
            or int((live & (y == 0)).sum()) != stats["documents"]
            or int(mask.sum()) != stats["supervised_targets"]
            or int((live & (mask == 0)).sum()) != stats["prompt_targets"]):
        raise ValueError("QA2 reply, prompt or EOS accounting changed")
    pad = -n % ROWS
    if pad:
        planes = np.pad(planes, ((0, pad), (0, 0), (0, 0)))
        planes[n:, 2] = -1
    facts = dict(manifest_sha=study.overlay_sha256, train_sha=meta["overlay_sha256"],
                 rows=n, pad=pad, documents=stats["documents"], turns=stats["turns"],
                 reply_targets=stats["supervised_targets"], prompt_targets=stats["prompt_targets"],
                 eos_targets=stats["documents"], panel_sha256=study.panel_id,
                 scorer_id=study.scorer_id, alternate_prompts_sha256=study.alternate_prompts_sha256)
    return planes, facts


def prepare(study: Study, root: Path):
    os.environ["KERAS_BACKEND"] = "torch"
    if type(study.prompt_weight) is not int or study.prompt_weight not in (0, 1):
        raise ValueError("Expected a prompt weight of 0 or 1")
    parent_arm = Path(study.parent) / "arm"
    parent = check_arm(parent_arm)
    cfg = parent["resolved"]
    receipt = json.loads((study.export.parents[1] / "receipt.json").read_bytes())
    if (cfg["env"].get("T64_DENSE_ARCH") != "s1" or cfg["data"]["micro_rows"] != 16
            or cfg["data"]["global_rows"] != ROWS or cfg["data"]["context"] != CONTEXT
            or receipt["step"] != 32768 or receipt["run_id"] != parent["run_id"]
            or receipt["binding_sha"] != parent["binding_sha"]
            or receipt["export_sha256"] != study.parent_export_sha256
            or file_digest(study.export) != study.parent_export_sha256):
        raise ValueError("Expected the selected S1 32768 parent and export")
    planes, facts = read_rows(study)
    if len(planes) != study.updates * ROWS:
        raise ValueError("One complete QA2 pass must fit the planned update count")
    return bind(root, parent, receipt, study, planes, facts, env=cfg["env"],
                variant="qa2-prompt" if study.prompt_weight else "qa2",
                role="treatment" if study.prompt_weight else "control", comparison="s1.reply",
                data=dict(packing="qa2-standalone", global_rows=ROWS, micro_rows=16, context=CONTEXT))


def bind(root, parent, receipt, study, planes, facts, *, env, variant, role, comparison, data):
    """Bind one weights-only pass to its input and the selected export."""
    cfg, steps = parent["resolved"], study.updates
    resolved = dict(study="s1-reply", arm=parent["arm"], variant=variant, graph_id=cfg["graph_id"],
                    graph_sha=parent["graph_sha"], commit=cfg["commit"], model=cfg["model"],
                    seed=cfg["seed"], env=env, updates=steps, looks=[steps],
                    role=role, comparison=comparison,
                    reply=dict(prompt_weight=study.prompt_weight, denominator="global_reply_targets"),
                    continuation=dict(parent_sha256=study.parent_export_sha256, parent_step=receipt["step"],
                                      parent_run_id=parent["run_id"], parent_mlflow_run_id=study.parent_mlflow_run_id),
                    execution=dict(cfg["execution"], world=1, checkpoint_every=steps),
                    optimizer=dict(name=cfg["optimizer"]["name"], lr=0.00016, schedule="constant",
                                   start_step=1, warmup=0),
                    data_sha=facts["manifest_sha"], data=dict(data, **facts))
    resolved["run_id"] = run_id_of(resolved)
    arm = root / "arm"
    arm.mkdir(parents=True, exist_ok=True)
    if not (arm / "resolved.json").exists():
        graph = arm / "model.keras.json"
        if not graph.exists():
            graph.symlink_to((Path(study.parent) / "arm" / graph.name).resolve())
        atomic_json(arm / "resolved.json", resolved)
    check_arm(arm, resolved["run_id"])
    return Chat(resolved["run_id"], facts, planes, study, receipt), steps


def run(study: Study, root: Path, l1: Path, *, prepare_only=False):
    chat, steps = prepare(study, root)
    return run_prepared(chat, steps, root, l1, prepare_only=prepare_only)


def run_prepared(chat, steps, root, l1, *, prepare_only=False):
    study = chat.study
    out = root / "run" / f"train{steps}"
    if prepare_only:
        return dict(run_id=chat.run_id, steps=steps, output=str(out), **chat.facts)
    done = out / "receipt.json"
    if done.is_file():
        receipt = json.loads(done.read_bytes())
    else:
        args = fit.parser().parse_args(["--arm-dir", str(root / "arm"), "--output", str(out),
                                       "--l1", str(l1), "--data", study.pack, "--expect-run-id", chat.run_id])
        receipt = fit.run(args, chat=chat)
    if (receipt["run_id"] != chat.run_id or receipt["step"] != steps
            or receipt["export_sha256"] != file_digest(out / "export/model.pt")
            or receipt["reply"]["prompt_weight"] != study.prompt_weight
            or any(receipt["reply"][k] != chat.facts[k] for k in ("reply_targets", "prompt_targets"))):
        raise ValueError("Saved reply study does not match the requested pass")
    if (out / "tracking-incomplete.json").exists():
        raise RuntimeError("Save complete. Recover publication with training.mlflow_hook on " + str(out))
    return {k: receipt[k] for k in ("run_id", "mlflow_run_id", "step", "export_sha256", "reply")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--l1", type=Path, default=Path(__file__).resolve().parents[2] / "work/trainer_core/l1")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    config = Study(**json.loads(args.study.read_bytes()))
    print(json.dumps(run(config, args.root.resolve(), args.l1, prepare_only=args.prepare_only), sort_keys=True))
