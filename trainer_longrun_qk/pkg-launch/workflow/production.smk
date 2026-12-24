"""One controller on WRX. Slurm and the machine profile own GPU assignment."""
from pathlib import Path
import os
import sys

project = Path(workflow.basedir).resolve().parent
sys.path.insert(0, str(project))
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
