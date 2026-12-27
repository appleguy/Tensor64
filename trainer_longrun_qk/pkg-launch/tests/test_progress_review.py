"""CPU-only tests. The toy receipts contain no weights, prompts or training rows."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from training import progress_review as pr
from training.longrun import Recipe

VERIFY = pr.verify_scores


def put(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data))


@pytest.fixture(autouse=True)
def linked_scores(monkeypatch):
    monkeypatch.setattr(pr, "verify_scores", lambda path, evidence: None)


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
        model = root/f"model{idx}"
        model.write_text(str(idx))
        export = pr.file_digest(model)
        put(root/f"run/train{step}/receipt.json",
            dict(status="partial", run_id="a"*64, step=step, seconds=step*0.1,
                 progress=[step*64,step], losses=[dict(step=step, loss=2.1, grad_norm=0.1)],
                 export=str(model), export_sha256=export))
        if idx:
            put(root/f"run/reviews/inputs/{step}.json",
                dict(run_id="a"*64, step=step, panel_id="fixed", scorer_id="s1",
                     primary="free_answers", export_sha256=export, baseline_export_sha256=previous,
                     effect=[0.1,1,2], everyday=[0,0,1], evidence="mlflow://example"))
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


def test_scoped_scorer_binding_preserves_plan_and_policy(tmp_path):
    plan = arm(tmp_path)
    original_recipe = (tmp_path / "next.json").read_bytes()
    health = pr.decide(tmp_path, 8192)
    evidence = tmp_path / "run/reviews/inputs/32768.json"
    change(evidence, scorer_id="b" * 64)
    assert pr.decide(tmp_path, 32768)["decision"] == "hold"

    binding_path = pr.scorer_binding_path(tmp_path, 32768)
    binding = dict(run_id="a" * 64, step=32768, export_sha256=pr.read(evidence)["export_sha256"],
                   planned_scorer_id="s1", scorer_id="b" * 64)
    put(binding_path, {**binding, "step": 65536})
    assert pr.decide(tmp_path, 32768)["decision"] == "hold"
    put(binding_path, binding)
    result = pr.decide(tmp_path, 32768)
    assert result["decision"] == "continue" and result["plan"] == plan
    assert result["scorer_binding"] == binding
    assert (tmp_path / "next.json").read_bytes() == original_recipe
    assert pr.read(pr.report_path(tmp_path, 8192)) == health
    pr.check(tmp_path, 32768, 65536)
    assert pr.decide(tmp_path, 65536)["decision"] == "continue"

    change(evidence, secondary={"facts": {"clean": [-3, -2, -1]}})
    assert pr.decide(tmp_path, 32768)["decision"] == "hold"
    with pytest.raises(ValueError):
        pr.check(tmp_path, 32768, 65536)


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

def test_no_automatic_go_if_everyday_uncertain(tmp_path):
    arm(tmp_path)
    pr.decide(tmp_path, 8192)
    change(tmp_path/"run/reviews/inputs/32768.json", everyday=[-1,0,1])
    assert pr.decide(tmp_path, 32768)["decision"] == "investigate"


@pytest.mark.parametrize("panel", ["facts", "everyday"])
@pytest.mark.parametrize("metric", ["clean", "joint"])
def test_linked_secondary_regression_holds(tmp_path, panel, metric):
    arm(tmp_path)
    pr.decide(tmp_path, 8192)
    path = tmp_path / "run/reviews/inputs/32768.json"
    # The upper bound touching zero does not veto a primary gain.
    change(path, secondary={panel: {metric: [-4, -2, 0]}})
    assert pr.decide(tmp_path, 32768)["decision"] == "continue"
    pr.check(tmp_path, 32768, 65536)

    change(path, secondary={panel: {metric: [-4, -2, -0.1]}})
    with pytest.raises(ValueError):
        pr.check(tmp_path, 32768, 65536)
    result = pr.decide(tmp_path, 32768)
    assert result["decision"] == "hold"
    assert result["reason"] == f"Regression in {panel} {metric}"


def test_malformed_secondary_interval_holds(tmp_path):
    arm(tmp_path)
    pr.decide(tmp_path, 8192)
    path = tmp_path / "run/reviews/inputs/32768.json"
    change(path, secondary={"facts": {"clean": [-4, -2]}})
    assert pr.decide(tmp_path, 32768)["decision"] == "hold"


def test_budget_and_real_export(tmp_path):
    plan = arm(tmp_path)
    change(tmp_path/"next.json", review={**plan, "max_gpu_hours": 0.25})
    assert "budget" in pr.decide(tmp_path, 8192)["reason"]
    change(tmp_path/"next.json", review=plan)
    (tmp_path/"model0").write_text("modified")
    assert "bytes changed" in pr.decide(tmp_path, 8192)["reason"]


def test_score_binding(tmp_path, monkeypatch):
    import io
    arm(tmp_path)
    path = tmp_path/"run/reviews/inputs/32768.json"
    rid = "0"*32
    change(path, evidence=f"https://example.test/#/experiments/1/runs/{rid}")
    evidence = pr.read(path)
    tags = {"tensor64.run_id": evidence["run_id"], "tensor64.stage": "train32768",
            "tensor64.receipt_export_sha256": evidence["export_sha256"],
            "tensor64.score.progress.status": "complete",
            "tensor64.score.progress.evidence_sha256": pr.file_digest(path)}
    payload = dict(run=dict(info=dict(run_id=rid,status="FINISHED"),
                           data=dict(tags=[dict(key=k, value=v) for k,v in tags.items()])))
    monkeypatch.setattr(pr, "urlopen", lambda *a, **kw: io.StringIO(json.dumps(payload)))
    VERIFY(path, evidence)
    change(path, effect=[1,2,3])
    with pytest.raises(ValueError):
        VERIFY(path, pr.read(path))


def test_pinned_decay_parent(tmp_path, monkeypatch):
    from training import longrun
    plan = arm(tmp_path)
    parent = tmp_path/"run/train32768"
    ckpt = parent/longrun.checkpoint(32768)
    ckpt.parent.mkdir()
    ckpt.write_bytes(b"synthetic")
    receipt = parent/"receipt.json"
    change(receipt, resolved_sha="b"*64, lightning_ckpt=str(ckpt))
    plan["control_export_sha256"] = pr.read(receipt)["export_sha256"]
    recipe = Recipe(env={}, parent_step=32768, looks=[32768,40960], stop=40960,
                    decay_updates=8192, parent_stage=str(parent), review=plan)
    base = pr.read(tmp_path/"arm/resolved.json")
    base.update(execution=dict(checkpoint_every=2048), model=dict(commit="f"*40),
                optimizer=dict(schedule="wsd"), seed=73)
    monkeypatch.setattr(longrun, "check_arm", lambda _: dict(
        resolved=base, graph=b"{}", run_id="a"*64, resolved_sha="b"*64))
    resolved, _ = recipe.resolve(tmp_path)
    assert resolved["updates"] == 490000 and resolved["seed"] == 73
    assert resolved["lineage"]["schedule_tail"] == dict(kind="wsd-linear", decay_start=32768,
                                                        decay_updates=8192)
    child = tmp_path/"child"
    put(child/"next.json", vars(recipe))
    put(child/"arm/resolved.json", resolved)
    assert pr.decide(child, 32768)["decision"] == "continue"
    pr.check(child, 32768, 40960)
    assert not (child/"run/train32768").exists()
    change(receipt, export_sha256="d"*64)
    with pytest.raises(ValueError):
        pr.check(child, 32768, 40960)


def test_decay_workflow_prepares_only_child(tmp_path):
    """Exercise the real coordinator up to the GPU boundary with a toy checkpoint."""
    if not os.getenv("SM"):
        pytest.skip("Set SM to the coordinator snakemake")
    from training import longrun
    from training.identity import check_arm, run_id_of

    plan = arm(tmp_path)
    package = longrun.PACKAGE
    base = tmp_path / "arm"
    fixture = package / "inputs/ctrl"
    original = check_arm(fixture)["resolved"]
    original.update(pr.read(base / "resolved.json"))
    original["optimizer"]["schedule"] = "wsd"
    original["execution"]["checkpoint_every"] = 2048
    original["run_id"] = run_id_of(original)
    put(base / "resolved.json", original)
    (base / "model.keras.json").symlink_to(fixture / "model.keras.json")
    parent = tmp_path / "run/train32768"
    ckpt = parent / longrun.checkpoint(32768)
    ckpt.parent.mkdir()
    ckpt.write_bytes(b"synthetic parent")
    receipt = parent / "receipt.json"
    change(receipt, run_id=original["run_id"], resolved_sha=check_arm(base)["resolved_sha"],
           lightning_ckpt=str(ckpt))
    plan["control_export_sha256"] = pr.read(receipt)["export_sha256"]
    child = tmp_path / "child"
    put(child / "next.json", dict(env={}, parent_step=32768, looks=[32768,40960], stop=40960,
                                  decay_updates=8192, parent_stage=str(parent), review=plan))
    def run(*args):
        command = [os.environ["SM"], *args, "-s", str(package / "workflow/production.smk"),
                   "--cores", "1", "--config", "recipe=next.json", f"base={base}", "python=no-gpu"]
        result = subprocess.run(command, cwd=child, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        assert result.returncode == 0, result.stdout
        return result.stdout

    assert "train40960" in run("-n", "production")
    run("run/reviews/32768.ok")
    pr.check(child, 32768, 40960)
    assert check_arm(child / "arm")["resolved"]["lineage"]["parent_run_id"] == original["run_id"]
    assert not (child / "run/train32768").exists()
    assert not (child / "run/train40960").exists()


def test_mixture_from_receipt_and_legacy_evidence(tmp_path):
    arm(tmp_path)
    resolved = tmp_path / "arm/resolved.json"
    data = pr.read(resolved)["data"]
    data["splice"] = dict(start_row=8192*64, overlay_sha256="b"*64)
    change(resolved, data=data)
    evidence = tmp_path / "run/reviews/inputs/8192.json"
    score = pr.read(tmp_path / "run/reviews/inputs/32768.json")
    export = pr.read(tmp_path / "run/train8192/receipt.json")["export_sha256"]
    put(evidence, dict(score, step=8192, export_sha256=export))
    assert pr.decide(tmp_path, 8192)["overlay_rows"] == 0
    evidence = tmp_path / "run/reviews/inputs/32768.json"
    change(evidence, baseline_export_sha256=export)
    assert pr.decide(tmp_path, 32768)["decision"] == "hold"
    change(tmp_path / "run/train32768/receipt.json", overlay_rows=123)
    result = pr.decide(tmp_path, 32768)
    assert result["decision"] == "continue"
    assert result["base_rows"] == 32768*64 - 123 and result["overlay_rows"] == 123
    change(evidence, overlay_rows=124)
    assert pr.decide(tmp_path, 32768)["decision"] == "hold"
