"""The operator places one chat study or one saved export in a working directory."""
import json
import os
from pathlib import Path
import sys

package = Path(workflow.basedir).resolve().parent
sys.path.insert(0, str(package))
if set(config) != {"stage"}:
    raise ValueError("Specify only stage=pass1, pass2, publish or score")
stage = config["stage"]
targets = {"pass1": "pass1/tracked.json", "pass2": "pass2/tracked.json",
           "publish": ["held.json", "everyday.json"], "score": ["held.json", "everyday.json"]}
if stage not in targets:
    raise ValueError("Unknown chat stage")

rule all:
    input: targets[stage]

if stage in ("pass1", "pass2"):
    from training.chat import Study
    study = Study(**json.loads(Path("study.json").read_bytes()))
    inputs = ["study.json", study.panel, str(study.export),
              str(Path(study.parent_stage) / "receipt.json"),
              *[str(Path(study.parent_arm) / name) for name in ("resolved.json", "model.keras.json")],
              *[str(Path(study.pack) / name) for name in ("manifest.json", "planes.npy", "kind.npy")]]
    python = os.environ.get("N1_TRAIN_PYTHON", sys.executable)

    rule chat:
        wildcard_constraints: number="[12]"
        input:
            inputs,
            previous=lambda w: ["pass1/tracked.json"] if w.number == "2" else []
        output: "pass{number}/tracked.json"
        shell:
            "PYTHONPATH={package:q} KERAS_BACKEND=torch {python:q} -B -m training.chat study.json {wildcards.number}"

else:
    from training.chat_publish import everyday_inputs, pack, score, score_everyday
    answers = Path(os.environ["N1_ANSWERS"]).resolve()

    if stage == "publish":
        rule export_console:
            input: "receipt.json", "export/model.pt"
            output: "model.npz", "model.npz.json"
            run:
                pack(json.loads(Path(input[0]).read_bytes()), Path(input[1]), Path(output[0]))

    rule held:
        input:
            "receipt.json", "model.npz", "model.npz.json",
            *[str(answers / "held" / name) for name in ("items.json", "manifest.json", "rows/genevery.txt")]
        output: "held.json"
        run:
            score(json.loads(Path(input[0]).read_bytes()), Path(input[1]), answers, Path(output[0]))

    rule everyday:
        input: "held.json", "model.npz", "model.npz.json", list(map(str, everyday_inputs(answers)))
        output: "everyday.json"
        run:
            score_everyday(json.loads(Path(input[0]).read_bytes()), Path(input[1]), answers, Path(output[0]))
