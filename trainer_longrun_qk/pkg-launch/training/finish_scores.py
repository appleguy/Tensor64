"""Operator-side adapters for the installed document and controlled fact scorers."""
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from .chat_data import file_digest
from .finish_chat import finish_receipt, read_json
from .identity import atomic_json


def parent(arm, save, recipe):
    receipt = finish_receipt(save / "receipt.json")
    resolved = read_json(recipe)
    if (receipt["run_id"] != resolved["run_id"] or
            receipt["resolved_sha"] != file_digest(recipe)):
        raise ValueError(f"{arm}: save and training recipe disagree")
    return dict(arm=arm, training_run_id=receipt["run_id"],
                export_sha256=receipt["export_sha256"], resolved_sha=receipt["resolved_sha"],
                overlay_sha256=resolved["data"]["splice"]["overlay_sha256"])


def plain_env(resolved):
    disabled = {"T64_FLEX_ATTN", "T64_ROUTE_ALL"}
    return {k: str(v) for k, v in resolved["env"].items()
            if k.startswith("T64_") and k not in disabled and not k.startswith("T64_COMPILE_")}


def linked_score(config, key, export_sha, args):
    name = "finish_" + key
    cmd = [config["log_python"], "-B", config["logger"], "--set", name,
           "--export-sha", export_sha, *args]
    result = subprocess.run(cmd, text=True, check=True, stdout=subprocess.PIPE)
    match = re.search(rf"score_log: {name} -> run ([0-9a-f]{{32}}) \(linked\)", result.stdout)
    if not match:
        raise RuntimeError(f"{name}: no linked MLflow score. Reuse local results on retry.")
    return match[1]


def document_score(config, tree, model, env, folder, identity):
    scorer, windows = config["doc_scorer"], config["windows"]
    pins = dict(width=128, scorer=file_digest(scorer),
                set_sha256=file_digest(windows), model_py=file_digest(tree / "trainer_core/l1/model.py"))
    artifact = folder / "doc128.npz"

    def matches(path):
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(z["meta"].item())
            expected = {k: v for k, v in env.items() if k.startswith("T64_")}
            expected["T64_CONTEXT"] = "128"
            return (meta.get("ckpt_sha256") == identity["export_sha256"]
                    and all(meta.get(k) == v for k, v in pins.items())
                    and all(meta["env"].get(k) == v for k, v in expected.items()))

    if not artifact.exists() or not matches(artifact):
        with TemporaryDirectory(dir=folder) as work:
            tmp = Path(work) / artifact.name
            subprocess.run([config["score_python"], "-B", scorer, tree, model, windows, tmp, "32"],
                           check=True, env=env)
            if not matches(tmp):
                raise ValueError("Unexpected doc128 scorer, windows or checkpoint")
            tmp.replace(artifact)
    return dict(**identity, pins=pins, npz_sha256=file_digest(artifact))


def controlled_rows(trial, output):
    """Retain only paired observations and opaque IDs. Text stays with the evaluator."""
    with (trial / "eval.jsonl").open() as f:
        prompts = {r["id"]: r for r in map(json.loads, f)}
    with (output / "items.jsonl").open() as f:
        scores = {r["id"]: r for r in map(json.loads, f) if r["readout"] == "plain"}
    if prompts.keys() != scores.keys():
        raise ValueError("Incomplete plain readout")
    rows = {}
    for key, swap in prompts.items():
        if "of" not in swap:
            continue
        item = swap["of"]
        own = prompts[item]
        if (item in rows or own["subject_id"] == swap["subject_id"] or
                own["relation"] != swap["relation"] or swap["split"] != own["split"] + "_swap"
                or own["answer"] != swap["answer"]):
            raise ValueError("Invalid swapped control")
        left, right = scores[item], scores[key]
        rows[item] = dict(subject=own["row"], partner=swap["row"], relation=own["relation"],
                          split=own["split"], hit=left["hit"], swapped=right["hit"],
                          loss_gain=right["gold_loss"] - left["gold_loss"])
    if not rows:
        raise ValueError("No paired observations")
    return dict(rows=rows, unpaired=len(prompts) - 2 * len(rows))


def trial_score(config, key, model, env, recipe, folder, identity):
    trial = Path(config["trials"]) / key
    scorer = trial.parent / "code/score_readout.py"
    tree = Path(config["evaluation_tree"])
    library = tree / "trainer_core/l1"
    tokenizer = library / "membank/tokenizer.json"
    pins = {p.name: file_digest(p) for p in
            (trial / "eval.jsonl", trial / "subjects.jsonl", scorer, tokenizer,
             library / "bankglue.py", library / "model.py", library / "membank/bank_eval.py",
             library / "membank/match.py", library / "membank/bank.py")}
    tag = dict(**identity, pins=pins)
    cache = folder / f"{key}.observations.json"
    if cache.exists():
        old = read_json(cache)
        if all(old.get(k) == v for k, v in tag.items()):
            return old
    with TemporaryDirectory(dir=folder) as work:
        out = Path(work) / "result"
        settings = Path(work) / "resolved.json"
        # The installed scorer reads env again, so use the same plain settings twice.
        atomic_json(settings, dict(env=plain_env(read_json(recipe))))
        subprocess.run([config["score_python"], "-B", scorer, tree, model, trial,
                        tokenizer, out, settings, "cuda"], check=True, env=env,
                       stdout=subprocess.DEVNULL)
        meta = read_json(out / "score.json")
        if (meta["ckpt_sha256"] != identity["export_sha256"] or
                meta["eval_sha256"] != pins["eval.jsonl"] or meta["script_sha256"] != pins[scorer.name]):
            raise ValueError("Readout does not match the selected save or trial")
        result = dict(**tag, **controlled_rows(trial, out))
        atomic_json(cache, result)
        return result


def score_parent(config, arm, key, paths, destination):
    save = Path(paths["save"]).resolve()
    run = Path(paths["run"]).resolve()
    recipe, model = run / "arm/resolved.json", save / "export/model.pt"
    identity = parent(arm, save, recipe)
    if file_digest(model) != identity["export_sha256"]:
        raise ValueError("Wrong parent export")
    env = {k: v for k, v in os.environ.items() if not k.startswith("T64_")}
    env.update(plain_env(read_json(recipe)), KERAS_BACKEND="torch", PYTHONDONTWRITEBYTECODE="1")
    folder = destination.parent
    folder.mkdir(parents=True, exist_ok=True)
    if key == "doc128":
        result = document_score(config, run / "code/work", model, env, folder, identity)
        args = ["--npz", folder / "doc128.npz"]
    else:
        result = trial_score(config, key, model, env, recipe, folder, identity)
        args = ["--tag", f"tensor64.finish_{key}.eval_sha256=" + result["pins"]["eval.jsonl"],
                "--tag", f"tensor64.finish_{key}.scorer_sha256=" + result["pins"]["score_readout.py"]]
        groups = {}
        for row in result["rows"].values():
            groups.setdefault(row["split"], []).append(row)
        for split, rows in groups.items():
            net = np.mean([r["hit"] - r["swapped"] for r in rows])
            loss = np.mean([r["loss_gain"] for r in rows])
            args.extend(["--metric", f"{split}.net={net}", "--metric", f"{split}.loss_gain={loss}"])
    if destination.exists():
        previous = read_json(destination)
        if all(previous.get(k) == v for k, v in result.items()) and previous.get("mlflow_run_id"):
            return
    result["mlflow_run_id"] = linked_score(config, key, identity["export_sha256"], args)
    atomic_json(destination, result)
