"""CPU export of one saved N1 model and a matched calibration recipe."""

from pathlib import Path
import sys


package = Path(workflow.basedir).resolve().parent
repo = package.parents[1]
source = package / "console_pack"
tree = Path(config["model_tree"]).expanduser().resolve()
trainer = tree / "trainer_core"
out = Path(config["output_dir"]).expanduser().resolve()
model = str(Path(config["checkpoint"]).expanduser().resolve())
resolved = [str(Path(config["resolved"]).expanduser().resolve())] if config.get("resolved") else []
web = config["web"]
inputs = {"web": str(Path(web["path"]).expanduser().resolve())}
offsets = {"web": int(web["row_start"])}
qa = config.get("qa")
if qa:
    inputs["qa"] = str(Path(qa["path"]).expanduser().resolve())
    offsets["qa"] = int(qa.get("row_start", 0))
mode = config.get("calibration", "selective" if qa else "full")
if mode not in ("selective", "full") or (mode == "selective" and not qa):
    raise ValueError("Use full calibration or supply both web and QA for selective calibration")
python = str(Path(config.get("python", sys.executable)).expanduser().absolute())
run_meta = str(out / "run-meta.json")
weights = str(out / "weights.npz")
moments = str(out / "calib_{side}.npz")
calibration = str(out / "calib.npz") if qa else moments.format(side="web")
pack = str(out / "gptq_act.t64pack")
quant_meta = str(out / "quant_meta.json")
prefix = "env CUDA_VISIBLE_DEVICES= PYTHONPATH={params.package:q} {params.python:q} -P -B"

wildcard_constraints:
    side="web|qa" if qa else "web"


rule all:
    input:
        pack, quant_meta


rule extract:
    input:
        model=model,
        resolved=resolved,
        code=[source / "extract.py", source / "model_config.py"]
    output:
        weights=weights,
        meta=run_meta
    params:
        package=str(package),
        python=python,
        resolved=["--resolved", *resolved] if resolved else []
    shell:
        prefix + " -m console_pack.extract --ckpt {input.model:q} {params.resolved:q} "
        "--out-npz {output.weights:q} --out-meta {output.meta:q}"


rule calibrate:
    input:
        model=model,
        meta=run_meta,
        rows=lambda w: inputs[w.side],
        code=[source / "calibrate.py", trainer / "l1/model.py",
              *sorted(trainer.glob("l1/*.py")), *sorted(trainer.glob("kernels/*.py"))]
    output:
        temp(moments) if qa else moments
    params:
        package=str(package),
        python=python,
        tree=str(tree),
        mode=lambda w: ["--mix-side", w.side] if mode == "selective" else [],
        offset=lambda w: offsets[w.side],
        rows=int(config.get("rows", 128)),
        batch=int(config.get("batch", 8))
    threads: int(config.get("threads", 8))
    log: str(out / "calib_{side}.log")
    shell:
        prefix + " -m console_pack.calibrate --tree {params.tree:q} "
        "--run-meta {input.meta:q} --ckpt {input.model:q} --data {input.rows:q} "
        "--row-start {params.offset} --rows {params.rows} --batch {params.batch} "
        "--threads {threads} {params.mode:q} --out-npz {output:q} > {log:q} 2>&1"


if qa:
    rule mix:
        input:
            web=moments.format(side="web"),
            qa=moments.format(side="qa"),
            code=source / "mix.py"
        output:
            calibration
        params:
            package=str(package),
            python=python
        shell:
            prefix + " -m console_pack.mix --web {input.web:q} --qa {input.qa:q} --out-npz {output:q}"


rule quantize:
    input:
        weights=weights,
        calibration=calibration,
        meta=run_meta,
        code=[source / "quantize.py", source / "w4.py", source / "model_config.py",
              trainer / "l1/export.py", trainer / "l1/quant.py"]
    output:
        pack=pack,
        meta=quant_meta
    params:
        package=str(package),
        python=python,
        tree=str(tree),
        blend=float(config.get("hblend", 1))
    threads: int(config.get("workers", 8))
    log: str(out / "quant.log")
    shell:
        prefix + " -m console_pack.quantize --tree {params.tree:q} "
        "--weights {input.weights:q} --calib {input.calibration:q} --run-meta {input.meta:q} "
        "--hblend {params.blend} --workers {threads} --out-pack {output.pack:q} "
        "--out-meta {output.meta:q} > {log:q} 2>&1"


rule export_console:
    input:
        model=model,
        pack=pack,
        code=[repo / "trainer_core/l1" / name for name in
              ("export_n1.py", "export.py", "quant.py", "architecture.py")]
    output:
        weights=str(out / "model.npz"),
        manifest=str(out / "model.npz.json")
    params:
        package=str(repo),
        python=python,
        revision=["--commit", str(config["export_revision"])] if config.get("export_revision") else []
    shell:
        prefix + " -m trainer_core.l1.export_n1 {input.model:q} "
        "{input.pack:q} {output.weights:q} {params.revision:q}"
