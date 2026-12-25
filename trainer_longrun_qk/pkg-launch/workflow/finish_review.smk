"""Optional comparison evidence. Invoke one target at a time as each save arrives."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(workflow.basedir).resolve().parent))
from training.finish_chat import FINISHES, read_json
from training.finish_review import report, score_answers
from training.finish_scores import score_parent

stage = config["stage"]
settings = read_json("review.json")

# Each request rechecks the local receipts. The score adapters reuse matching
# results even after a partial copy, a failed log or a change to another arm.
if stage == "report":
    rule report_pair:
        input:
            "comparison.json",
            [f"{arm}/{name}" for arm in FINISHES for name in
             ("receipt.json", "resolved.json", "model.npz", "model.npz.json", "held.json")]
        run:
            report(settings)

else:
    arm = config["arm"]
    if arm not in FINISHES:
        raise ValueError("Expected arm=main or arm=facts")
    folder = Path("review", arm)

    if stage == "answers":
        rule actual_answers:
            input:
                f"{arm}/receipt.json", f"{arm}/held.json", f"{arm}/resolved.json",
                f"{arm}/model.npz", f"{arm}/model.npz.json", "facts/resolved.json",
                settings["panel"], settings["reader"]
            run:
                score_answers(settings, arm, folder)

    elif stage in ("doc128", "facts", "games"):
        parent_paths = read_json("finish.json")["parents"][arm]
        save = Path(parent_paths["save"])
        recipe = Path(parent_paths["run"]) / "arm/resolved.json"
        if stage == "doc128":
            sources = [settings["doc_scorer"], settings["windows"]]
        else:
            trials = Path(settings["trials"])
            sources = [str(trials / "code/score_readout.py"), str(trials / stage / "eval.jsonl"),
                       str(trials / stage / "subjects.jsonl")]
        rule parent_score:
            input:
                str(save / "receipt.json"), str(save / "export/model.pt"), str(recipe),
                settings["logger"], sources
            run:
                score_parent(settings, arm, stage, parent_paths, folder / (stage + ".json"))

    else:
        raise ValueError("Expected stage=answers, doc128, facts, games or report")
