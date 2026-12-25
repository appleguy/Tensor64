"""CPU-only tests. The toy receipts contain no weights, prompts or training rows."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from training import progress_review as pr
from training.longrun import Recipe


def put(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data))


def arm(root):
    steps = [8192, 32768, 65536, 98304]
    plan = dict(hypothesis="improve replies", primary="free_answers", panel_id="fixed",
                scorer_id="s1", question="Does the next interval improve endings?",
                control_export_sha256="c"*64, max_steps=98304, max_gpu_hours=16)
    put(root/"next.json", dict(review=plan, env={}, looks=steps, parent_step=None))
    put(root/"manifest.json", dict(rows=98304*64))
    put(root/"arm/resolved.json", dict(looks=steps, updates=490000, run_id="a"*64,
        data=dict(path=str(root), global_rows=64)))
    previous = plan["control_export_sha256"]
    for idx, step in enumerate(steps):
        export = str(idx)*64
        put(root/f"run/train{step}/receipt.json",
            dict(status="partial", run_id="a"*64, step=step, seconds=step*0.1,
                 progress=[step*64,step], losses=[dict(step=step, loss=2.1, grad_norm=0.1)],
                 export_sha256=export))
        if idx:
            put(root/f"run/reviews/inputs/{step}.json",
                dict(run_id="a"*64, step=step, panel_id="fixed", scorer_id="s1",
                     primary="free_answers", export_sha256=export, baseline_export_sha256=previous,
                     effect=[0.1,1,2], everyday=[-1,0,1], evidence="mlflow://example"))
            previous = export
    return plan


def change(path, **fields):
    put(path, {**pr.read(path), **fields})


def test_go_retry_and_no_skip(tmp_path):
    plan = arm(tmp_path)
    assert pr.decide(tmp_path, 8192)["decision"] == "continue"
    assert pr.decide(tmp_path, 32768)["decision"] == "continue"
    dest = pr.report_path(tmp_path, 32768)
    before = dest.stat().st_mtime_ns
    pr.decide(tmp_path, 32768)
    assert dest.stat().st_mtime_ns == before
    pr.check(tmp_path, 32768, 65536)
    with pytest.raises(ValueError):
        pr.check(tmp_path, 32768, 98304)
    assert pr.decide(tmp_path, 65536)["decision"] == "continue"
    assert pr.decide(tmp_path, 98304)["decision"] == "complete"
    assert pr.read(tmp_path/"arm/resolved.json")["updates"] == 490000
    with pytest.raises(ValueError):
        Recipe(env={}, looks=[8192,65536], parent_step=None, review=plan)
    with pytest.raises(ValueError):
        Recipe(env={}, looks=[8192,32768], parent_step=None)


def test_flat_twice(tmp_path):
    arm(tmp_path)
    pr.decide(tmp_path, 8192)
    for step in (32768,65536):
        change(tmp_path/f"run/reviews/inputs/{step}.json", effect=[-1,0,1])
    assert pr.decide(tmp_path, 32768)["decision"] == "investigate"
    pr.check(tmp_path, 32768, 65536)
    assert pr.decide(tmp_path, 65536)["decision"] == "hold"
    with pytest.raises(ValueError):
        pr.check(tmp_path, 65536, 98304)


@pytest.mark.parametrize("patch", [
    dict(effect=[-3,-2,-1]), dict(everyday=[-3,-2,-1]), dict(effect=[3,1,0]),
    dict(effect=[0,float("nan"),3]), dict(panel_id="other"), dict(scorer_id="other"),
    dict(export_sha256="e"*64), dict(run_id="f"*64), dict(baseline_export_sha256="b"*64),
    dict(step=8192), dict(unexpected_replay=True), dict(regression="bad endings"),
])
def test_stale_or_bad_inputs(tmp_path, patch):
    arm(tmp_path)
    pr.decide(tmp_path, 8192)
    pr.decide(tmp_path, 32768)
    change(tmp_path/"run/reviews/inputs/32768.json", **patch)
    with pytest.raises(ValueError):
        pr.check(tmp_path, 32768, 65536)
    assert pr.decide(tmp_path, 32768)["decision"] == "hold"


def test_missing_then_recovered_and_replay(tmp_path):
    arm(tmp_path)
    pr.decide(tmp_path, 8192)
    p = tmp_path/"run/reviews/inputs/32768.json"
    evidence = pr.read(p)
    p.unlink()
    assert pr.decide(tmp_path, 32768)["decision"] == "hold"
    put(p, evidence)
    assert pr.decide(tmp_path, 32768)["decision"] == "continue"
    change(tmp_path/"manifest.json", rows=32768*64)
    assert pr.decide(tmp_path, 32768)["decision"] == "hold"


def test_cli_without_venv(tmp_path):
    plan = arm(tmp_path)
    change(tmp_path/"next.json", review=None)
    put(tmp_path/"review-plan.json", plan)
    cli = [sys.executable, "-I", "-B", pr.__file__]
    args = ["check",str(tmp_path),"8192","32768"]
    assert subprocess.run(cli+args).returncode == 10
    subprocess.run(cli+["decide",str(tmp_path),"8192"], check=True)
    subprocess.run(cli+args, check=True)
    change(tmp_path/"run/train8192/receipt.json", progress=[1,8192])
    assert subprocess.run(cli+args).returncode == 10


def test_snakemake_boundary(tmp_path):
    if not os.getenv("SM"):
        pytest.skip("Set SM to the coordinator snakemake")
    arm(tmp_path)
    package = Path(pr.__file__).resolve().parents[1]
    cli = [os.environ["SM"], "-s",str(package/"workflow/production.smk"),"--cores","1",
           "--config","recipe=next.json",f"base={package/'inputs/ctrl'}","python=not-a-trainer"]
    def run(*args):
        return subprocess.run(cli[:1]+list(args)+cli[1:], cwd=tmp_path,
                              stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    dry = run("-n", "production")
    assert not dry.returncode and "review_stage" in dry.stdout, dry.stdout
    (tmp_path/"run/train8192/files.sha256").touch()
    result = run("run/reviews/8192.ok","--allowed-rules","review_stage")
    assert not result.returncode, result.stdout
    assert pr.read(pr.report_path(tmp_path, 8192))["decision"] == "continue"
    (tmp_path/"run/train32768/files.sha256").touch()
    (tmp_path/"run/reviews/inputs/32768.json").unlink()
    result = run("run/reviews/32768.ok","--allowed-rules","review_stage")
    assert result.returncode and not (tmp_path/"run/reviews/32768.ok").exists()
    assert pr.read(pr.report_path(tmp_path, 32768))["decision"] == "hold"
