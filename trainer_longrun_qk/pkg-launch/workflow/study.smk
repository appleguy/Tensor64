"""One allocation per study. Keep hardware ownership in the outer allocation."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(workflow.basedir).resolve().parent))
from training.profile_study import Study

study = Study(**config)
modes = ["ctl", *study.candidates]
root = "profiles/{shape}/{mode}"
summary = root + "/summary.json"
arm = root + "/arm/"
kernel = "profiles/{shape}/kernels.json"
use_kernel = study.kernels and bool(set(study.candidates) & {"compact", "transpose", "retain", "compact-tiles"})

rule all:
    input:
        expand("pairs/{shape}/{mode}.json", shape=study.shapes, mode=study.candidates)

rule prepare:
    input:
        expand(arm + "resolved.json", shape=study.shapes, mode=modes)

rule resolve_arm:
    input:
        [str(Path(study.base) / "resolved.json"), str(Path(study.base) / "model.keras.json")]
        + ([study.parent_checkpoint, study.parent_trace] if study.parent_checkpoint else [])
    output:
        arm + "resolved.json", arm + "model.keras.json"
    params:
        card=study.card, revision=study.revision
    run:
        study.prepare(wildcards.shape, wildcards.mode, Path(output[0]).parent)

rule update_profile:
    input:
        recipe=arm + "resolved.json", graph=arm + "model.keras.json",
        control=lambda w: ([summary.format(shape=w.shape, mode="fused-silu")] if w.mode == "ctl" else [])
            if study.fused_first else ([] if w.mode == "ctl" else [summary.format(shape=w.shape, mode="ctl")])
    output:
        summary, root + "/run/steps.jsonl", root + "/run/identity.json"
    resources:
        gpu=1
    run:
        control = Path(input.control[0]) if input.control and not study.fused_first else None
        study.profile(wildcards.shape, wildcards.mode, Path(output[0]).absolute().parent, control)

rule layout_kernel:
    input:
        [] if study.candidates == ["compact-tiles"] else lambda w: expand(summary, shape=w.shape, mode=modes)
    output:
        kernel
    resources:
        gpu=1
    run:
        study.bench(wildcards.shape, Path(output[0]).absolute())

rule paired_report:
    input:
        control="profiles/{shape}/ctl/summary.json", candidate=summary,
        kernel=[kernel] if use_kernel else []
    output:
        "pairs/{shape}/{mode}.json"
    run:
        study.invoke("-m", "training.profile_study", Path(input.control).parent,
                     Path(input.candidate).parent, output[0], *input.kernel)
