"""Compare the two finished parents, then prepare and train one chat study."""
import os
from pathlib import Path
import sys

package = Path(workflow.basedir).resolve().parent
sys.path.insert(0, str(package))
from training import finish_chat as finish
from training.chat_publish import everyday_inputs, pack, score, score_everyday

targets = dict(compare="comparison.json", select="winner.json", known="known.json",
               pack="study.json", pass1="pass1/tracked.json")
if set(config) != {"stage"} or config["stage"] not in targets:
    raise ValueError("Specify stage=compare, select, known, pack or pass1")
stage = config["stage"]

rule all:
    input: targets[stage]

if stage == "compare":
    settings = finish.read_json("finish.json") if Path("finish.json").is_file() else {}
    answers = Path(os.environ["N1_ANSWERS"]).resolve()
    panel_inputs = [str(answers / "held" / name) for name in
                    ("items.json", "manifest.json", "rows/genevery.txt")]

    rule export_console:
        wildcard_constraints: arm="main|facts"
        input: "{arm}/receipt.json", "{arm}/export/model.pt"
        output: "{arm}/model.npz", "{arm}/model.npz.json"
        params: step=lambda w: finish.expected_step(settings, w.arm)
        run:
            pack(finish.finish_receipt(input[0], params.step), Path(input[1]), Path(output[0]))

    rule held:
        wildcard_constraints: arm="main|facts"
        input: "{arm}/receipt.json", "{arm}/model.npz", "{arm}/model.npz.json", panel_inputs
        output: "{arm}/held.json"
        params: step=lambda w: finish.expected_step(settings, w.arm)
        run:
            score(finish.finish_receipt(input[0], params.step), Path(input[1]), answers, Path(output[0]))

    rule everyday:
        wildcard_constraints: arm="main|facts"
        input:
            "{arm}/held.json", "{arm}/model.npz", "{arm}/model.npz.json",
            list(map(str, everyday_inputs(answers)))
        output: "{arm}/everyday.json"
        run:
            score_everyday(finish.read_json(input[0]), Path(input[1]), answers, Path(output[0]))

    rule compare:
        input:
            [f"{arm}/{name}" for arm in finish.FINISHES for name in
             ("held.json", "everyday.json", "receipt.json")]
        output: "comparison.json"
        params: steps=[finish.expected_step(settings, arm) for arm in finish.FINISHES]
        run:
            finish.compare(Path.cwd(), Path(output[0]), settings)

elif stage == "select":
    rule select:
        input: "comparison.json", "choice.json"
        output: "winner.json"
        run:
            finish.select(input[0], input[1], output[0])

else:
    settings = finish.read_json("finish.json")
    winner = finish.read_json("winner.json")
    run_root, save, model = finish.parent_paths(winner, settings)
    known_home = Path(settings["known_home"])
    panel = str(Path(settings["panel"]).resolve())
    pack_files = [f"pack/{name}" for name in finish.PACK_FILES]
    python = os.environ.get("N1_TRAIN_PYTHON", sys.executable)

    rule known:
        input:
            "finish.json", "winner.json", str(save / "receipt.json"), str(model),
            str(run_root / "arm/resolved.json"), str(known_home / "knows.sh"),
            str(known_home / "friday/facts-262.jsonl"), str(known_home / "friday/facts-new.jsonl")
        output: "known.json"
        run:
            finish.score_known(winner, settings, Path(output[0]))

    rule pack_study:
        input: "winner.json", "known.json"
        params: options=settings["pack"]
        output: pack_files
        run:
            finish.pack_study(winner, finish.read_json(input[1]), settings, Path("pack"))

    rule study:
        input: "finish.json", "winner.json", pack_files, panel,
            str(save / "receipt.json"), str(run_root / "arm/resolved.json")
        output: "study.json"
        run:
            finish.write_study(winner, settings, Path("pack"), Path(output[0]))

    rule pass1:
        input:
            "study.json", pack_files, panel, str(model), str(save / "receipt.json"),
            str(run_root / "arm/resolved.json"), str(run_root / "arm/model.keras.json")
        output: "pass1/tracked.json"
        shell:
            "PYTHONPATH={package:q} KERAS_BACKEND=torch {python:q} -B -m training.chat study.json 1"
