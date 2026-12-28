"""One controller on WRX. Slurm and the machine profile own GPU assignment."""
from pathlib import Path
import os
import sys

project = Path(workflow.basedir).resolve().parent
sys.path.insert(0, str(project))

if "recipe" in config:
    import json
    from training import progress_review
    from training.longrun import Recipe, prepare as prepare_arm, stage as train_stage

    recipe = Path(config["recipe"]).resolve()
    base = Path(config["base"]).resolve()
    plan = Recipe(**json.loads(recipe.read_bytes()))
    stamp = "run/train{step}/files.sha256"

    reviewed = "run/reviews/{step}.ok"
    def dependency(step):
        return (reviewed if plan.review is not None else stamp).format(step=step)

    rule production:
        input:
            dependency(plan.looks[-1])

    localrules: prepare, review_stage

    rule review_stage:
        input:
            lambda w: [*rules.prepare.output, str(Path(plan.parent_stage) / "receipt.json")]
                      if int(w.step) == plan.parent_step else [stamp.format(step=w.step)],
            lambda w: [str(p)] if (p := Path("run/reviews/inputs") / f"{w.step}.json").exists() else [],
            lambda w: [str(p)] if (p := progress_review.scorer_binding_path(Path.cwd(), w.step)).exists() else []
        output:
            reviewed
        wildcard_constraints:
            step="(?:" + "|".join(map(str, plan.looks)) + ")"
        run:
            step = int(wildcards.step)
            result = progress_review.decide(Path.cwd(), step)
            if result["decision"] == "hold":
                raise ValueError(f"Review held at {step}: {result['reason']}")
            Path(output[0]).write_text(result["decision"] + "\n")

    rule prepare:
        input:
            recipe=str(recipe), resolved=str(base / "resolved.json"), graph=str(base / "model.keras.json"),
            splice=[str(Path(plan.finish) / "splice.json")] if plan.finish else [],
            row_map=[str(Path(plan.educational_mix["path"]) / name)
                     for name in ("manifest.json", "pairs.u32le")] if plan.educational_mix else []
        output:
            "arm/resolved.json", "arm/model.keras.json", "next.sha256",
            [] if recipe == Path("next.json").resolve() else ["next.json"]
        run:
            prepare_arm(base, recipe, Path.cwd())

    rule train:
        input:
            arm=rules.prepare.output,
            prior=lambda w: [dependency(plan.previous(int(w.step)))] if int(w.step) != plan.looks[0] else []
        output:
            stamp
        wildcard_constraints:
            step="(?:" + "|".join(map(str, plan.looks)) + ")"
        params:
            python=config["python"]
        resources:
            gpu=1
        run:
            train_stage(Path.cwd(), params.python, int(wildcards.step), base)
else:
    from training.identity import check_arm
    from experiments.production import graph, order_after

    arm = "ctrl"
    inputs = project / ("inputs" if (project / "deploy.json").is_file() else "proof/run/contract-v1")
    identity = check_arm(inputs / arm)
    home = Path(os.environ.get("N1_HOME", "..")).resolve()
    run = home / "runs" / identity["run_id"]
    stamp = str(run / "done" / "{stage}.json")
    target = config.get("target", "report")
    # Only one process may own a run. Snakemake 9.16.3 dispatched two siblings
    # together even with --cores 1 and slot=1. Precedence is explicit in the DAG.
    # Only prior (data prerequisites) is passed to the stage and recorded as input.
    requires = graph()
    ordered = order_after()
    if target not in requires:
        raise ValueError("Unknown production target")

    rule production:
        input:
            stamp.format(stage=target)

    rule stage:
        input:
            manifest = str(inputs / arm / "resolved.json"),
            graph = str(inputs / arm / "model.keras.json"),
            prior = lambda w: [stamp.format(stage=s) for s in requires[w.stage]],
            serial = lambda w: [stamp.format(stage=ordered[w.stage])] if w.stage in ordered else []
        output: stamp
        wildcard_constraints:
            stage = "(?:" + "|".join(requires) + ")"
        params:
            python = sys.executable,
            package = str(project),
            root = str(home)
        resources:
            slot = 1
        shell:
            "cd {params.package:q} && {params.python:q} -B -m experiments.production --home {params.root:q} "
            "--stage {wildcards.stage:q} --out {output:q} {input.prior:q}"
