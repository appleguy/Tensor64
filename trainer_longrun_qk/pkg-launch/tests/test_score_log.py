"""Exercise the real scoring CLI against isolated MLflow stores."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys

from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
import numpy as np
import pytest

from training import finish_scores, score_log


PACKAGE = Path(score_log.__file__).resolve().parents[1]
EXPORT = "a" * 64
OTHER_EXPORT = "b" * 64


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'tracking.db'}")
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("PYTHONPATH", str(PACKAGE))
    monkeypatch.setenv("SLURM_JOB_ID", "42")
    client = MlflowClient(tracking_uri=os.environ["MLFLOW_TRACKING_URI"])
    experiment = client.create_experiment("training fixture", artifact_location=(tmp_path / "artifacts").as_uri())
    return client, experiment


def training_run(store, digest=EXPORT, status="FINISHED", tag=score_log.RECEIPT_EXPORT, **tags):
    client, experiment = store
    run = client.create_run(experiment, tags={tag: digest, "tensor64.receipt_step": "17",
                                              "tensor64.slurm_job_id": "23", **tags})
    if status != "RUNNING":
        client.set_terminated(run.info.run_id, status=status)
    return run.info.run_id


def cli(*args, check=True):
    return subprocess.run([sys.executable, "-B", "-m", "training.score_log", *args],
                          check=check, text=True, capture_output=True)


def run_id(result, score_set, linked):
    status = "linked" if linked else "UNLINKED"
    match = re.fullmatch(rf"score_log: {score_set} -> run ([0-9a-f]{{32}}) \({status}\) \{{.*\}}\n",
                         result.stdout)
    assert match, result
    return match[1]


def test_document_score_uploads_arrays_and_records_receipt_step(store, tmp_path):
    client, _ = store
    checkpoint = tmp_path / "export.pt"
    checkpoint.write_bytes(b"synthetic checkpoint")
    export_sha = score_log.file_digest(checkpoint)
    expected_run = training_run(store, export_sha)
    npz = tmp_path / "sample.npz"
    np.savez(npz, nll=[4.0, 6.0], targets=[2, 2], eos_nll=[1.0, 3.0], eos_targets=[1, 1],
             meta=json.dumps(dict(mean_nll=2.5, mean_nll_no_eos=3.0, ckpt_sha256=export_sha,
                                  set_sha256=OTHER_EXPORT, scorer=EXPORT, model_py=OTHER_EXPORT)))
    summary = tmp_path / "summary.json"
    summary.write_text("{}")
    result = cli("--set", "doc128", "--ckpt", checkpoint, "--npz", npz, "--artifact", summary,
                 "--metric", "paired=0.125", "--tag", "fixture.note=a=b")
    assert run_id(result, "doc128", linked=True) == expected_run

    run = client.get_run(expected_run)
    prefix = "tensor64.score.doc128"
    assert run.info.status == "FINISHED"
    assert run.data.tags["tensor64.slurm_job_id"] == "23"
    assert run.data.tags[f"{prefix}.slurm_job_id"] == "42"
    assert run.data.tags[f"{prefix}.npz_sha256"] == score_log.file_digest(npz)
    assert run.data.tags[f"{prefix}.panel_sha256"] == OTHER_EXPORT
    assert run.data.tags[f"{prefix}.ckpt_sha256"] == export_sha
    assert run.data.tags[f"{prefix}.scorer_sha256"] == EXPORT
    assert run.data.tags[f"{prefix}.model_py_sha256"] == OTHER_EXPORT
    assert run.data.tags["fixture.note"] == "a=b"
    assert run.data.tags[f"{prefix}.status"] == "complete"
    assert run.data.tags["tensor64.scored.doc128"] == "1"
    assert run.data.tags[f"tensor64.score_done_export.{export_sha}"] == "1"
    assert run.data.metrics == {
        "score.doc128.mean_nll": 2.5, "score.doc128.mean_nll_no_eos": 3.0,
        "score.doc128.targets": 4.0, "score.doc128.windows": 2.0, "score.doc128.paired": 0.125,
    }
    assert client.get_metric_history(expected_run, "score.doc128.mean_nll")[0].step == 17
    assert {item.path for item in client.list_artifacts(expected_run, "score/doc128")} == {
        "score/doc128/sample.npz", "score/doc128/summary.json",
    }


def test_summary_only_direct_script_supports_finish_scores(store):
    client, _ = store
    reference = training_run(store, tag=score_log.LEGACY_EXPORT, status="RUNNING")
    result = finish_scores.linked_score(
        {"log_python": sys.executable, "logger": score_log.__file__}, "facts", EXPORT,
        ["--ckpt", "absent.pt", "--metric", "matched.net=0.25",
         "--tag", f"tensor64.finish_facts.npz_sha256={OTHER_EXPORT}"],
    )
    assert result == reference
    run = client.get_run(reference)
    assert run.info.status == "RUNNING"
    assert run.data.tags["tensor64.score.finish_facts.npz_sha256"] == OTHER_EXPORT
    assert run.data.metrics == {"score.finish_facts.matched.net": 0.25}
    assert not client.list_artifacts(reference)


def test_prefers_receipt_and_does_not_link_ambiguous_or_failed_runs(store):
    client, _ = store
    legacy = training_run(store, tag=score_log.LEGACY_EXPORT)
    rejected = {training_run(store, status="FAILED"), training_run(store, status="KILLED")}
    running = training_run(store, status="RUNNING")
    reference = training_run(store)
    args = ("--set", "ensemble", "--export-sha", EXPORT, "--metric", "gain=0.5")
    assert run_id(cli(*args), "ensemble", linked=True) == reference
    assert set(client.get_run(reference).data.tags["tensor64.link_rejected_failed"].split()) == rejected

    second = training_run(store)
    unlinked = run_id(cli(*args), "ensemble", linked=False)
    run = client.get_run(unlinked)
    assert set(run.data.tags["tensor64.link_ambiguous"].split()) == {running, reference, second}
    assert run.info.status == "FINISHED"
    assert client.get_run(legacy).data.metrics == client.get_run(second).data.metrics == {}


def test_collision_replays_reuse_their_unlinked_run(store):
    client, _ = store
    original = training_run(store)
    original_name = client.get_run(original).info.run_name
    args = ("--set", "packcalib", "--export-sha", EXPORT)
    first = cli(*args, "--tag", f"tensor64.packcalib.npz_sha256={EXPORT}", "--metric", "loss=1",
                "--tag", "model=example/Control@12345678")
    assert run_id(first, "packcalib", linked=True) == original
    other = (*args, "--tag", f"tensor64.packcalib.npz_sha256={OTHER_EXPORT}", "--metric", "loss=2",
             "--tag", f"tensor64.variant_of_ckpt={EXPORT}", "--tag", "model=example/Candidate@abcdef12")
    collision = run_id(cli(*other), "packcalib", linked=False)
    assert run_id(cli(*other), "packcalib", linked=False) == collision
    assert client.get_run(original).info.run_name == original_name
    assert client.get_run(original).data.metrics["score.packcalib.loss"] == 1
    run = client.get_run(collision)
    assert run.info.run_name == "Candidate · packcalib · abcdef12"
    assert run.data.tags["tensor64.score_collision_with"] == original
    assert run.data.tags["tensor64.variant_of_ckpt"] == EXPORT
    assert run.data.metrics["score.packcalib.loss"] == 2


def test_calibration_variant_keeps_its_reference_and_can_be_found_by_export(store):
    client, _ = store
    reference = training_run(store)
    variant = cli("--set", "packcalib", "--export-sha", OTHER_EXPORT, "--metric", "loss=3",
                  "--tag", f"tensor64.export_sha256={OTHER_EXPORT}",
                  "--tag", f"tensor64.variant_of_ckpt={EXPORT}")
    variant_id = run_id(variant, "packcalib", linked=False)
    replay = cli("--set", "packcalib", "--export-sha", OTHER_EXPORT, "--metric", "loss=3")
    assert run_id(replay, "packcalib", linked=True) == variant_id
    assert client.get_run(variant_id).data.tags["tensor64.variant_of_ckpt"] == EXPORT
    assert not client.get_run(reference).data.metrics


def test_legacy_npz_replays_in_an_explicit_offline_store(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    uri = (tmp_path / "offline").as_uri()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("PYTHONPATH", str(PACKAGE))
    client = MlflowClient(tracking_uri=uri)
    experiment = client.create_experiment("offline training")
    reference = training_run((client, experiment))
    npz = tmp_path / "legacy.npz"
    np.savez(npz, nll=[2.0], targets=[2], eos_nll=[4.0], eos_targets=[1])
    result = cli("--set", "doc128", "--export-sha", EXPORT, "--npz", npz)
    assert run_id(result, "doc128", linked=True) == reference
    run = client.get_run(reference)
    assert run.data.metrics["score.doc128.mean_nll"] == 2.0
    assert run.data.metrics["score.doc128.mean_nll_no_eos"] == 1.0


def test_checkpoint_mismatch_has_no_tracking_effect(store, tmp_path):
    client, experiment = store
    reference = training_run(store)
    npz = tmp_path / "wrong.npz"
    np.savez(npz, nll=[2.0], targets=[2], eos_nll=[1.0], eos_targets=[1],
             meta=json.dumps({"ckpt_sha256": OTHER_EXPORT}))
    result = cli("--set", "doc128", "--export-sha", EXPORT, "--npz", npz, check=False)
    assert result.returncode == 1
    assert "different checkpoint" in result.stderr
    assert not client.get_run(reference).data.metrics
    assert [r.info.run_id for r in client.search_runs([experiment])] == [reference]
    assert client.get_experiment_by_name(score_log.UNLINKED_EXPERIMENT) is None


def test_missing_tracking_uri_requires_explicit_configuration(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setenv("PYTHONPATH", str(PACKAGE))
    result = cli("--set", "summary", "--metric", "loss=1", check=False)
    assert result.returncode == 2
    assert "set MLFLOW_TRACKING_URI" in result.stderr
    assert not list(tmp_path.iterdir())


def test_artifact_failure_never_marks_a_score_complete(store, monkeypatch):
    client, _ = store
    reference = training_run(store)

    def fail_upload(*_args):
        raise MlflowException("fixture failure")

    monkeypatch.setattr(client, "log_artifact", fail_upload)
    for sha in (EXPORT, OTHER_EXPORT):
        with pytest.raises(MlflowException, match="fixture failure"):
            score_log.log_score(client, "console", sha, None, {"gain": 1}, {}, {}, ["report"])
    unlinked = client.get_experiment_by_name(score_log.UNLINKED_EXPERIMENT)
    failed, = client.search_runs([unlinked.experiment_id])
    assert failed.info.status == "FAILED"
    assert client.get_run(reference).info.status == "FINISHED"
    for run in (client.get_run(reference), failed):
        assert run.data.tags["tensor64.score.console.status"] == "incomplete"
        assert "tensor64.scored.console" not in run.data.tags
        assert not any(key.startswith("tensor64.score_done_export.") for key in run.data.tags)


def test_script_and_module_publish_only_the_new_score(store, monkeypatch, tmp_path):
    client, _ = store
    rid = training_run(store)
    monkeypatch.setenv("T64_MLFLOW_ARTIFACT_HOST", "destination")
    monkeypatch.setenv("T64_MLFLOW_ARTIFACT_ROOT", str(tmp_path / "artifacts"))
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    saved = tmp_path / "score.json"
    saved.write_text("{}")
    args = ["--set", "probe", "--artifact", str(saved), "--export-sha", EXPORT]
    rsync = tmp_path / "rsync"
    rsync.write_text("#!/bin/sh\nexit 1\n")
    rsync.chmod(0o755)
    failed = cli(*args, check=False)
    assert failed.returncode == 3 and rid in failed.stderr
    assert client.get_run(rid).data.tags["tensor64.score.probe.status"] == "incomplete"
    rsync.write_text("#!/bin/sh\ncat > selected\n")
    result = subprocess.run([sys.executable, "-B", score_log.__file__, *args],
                            check=True, text=True, capture_output=True)
    assert run_id(result, "probe", True) == rid
    assert (tmp_path / "selected").read_bytes() == b"score/probe/score.json\0"
    assert client.get_run(rid).data.tags["tensor64.score.probe.status"] == "complete"


def test_expected_work_survives_partial_exit_and_replay(store, tmp_path, monkeypatch):
    client, _ = store
    common = ["--set", "answers", "--work-id", "pair.model", "--export-sha", EXPORT, "--tag", "model=repo@rev"]
    assert score_log.main([*common, "--check"]) == 3
    begin = [*common, "--begin", "--expect", "result.json", "--expect", "info.json"]
    assert score_log.main(begin) == score_log.main(begin) == 0
    exp = client.get_experiment_by_name(score_log.UNLINKED_EXPERIMENT)
    rid = client.search_runs([exp.experiment_id])[0].info.run_id
    assert score_log.main([*common, "--check"]) == 3
    result, info = tmp_path / "result.json", tmp_path / "info.json"
    result.write_text("{}")
    assert score_log.main([*common, "--artifact", str(result)]) == 3
    info.write_text("{}")
    complete = [*common, "--artifact", str(result), "--artifact", str(info), "--metric", "hit=0.5"]
    with monkeypatch.context() as patch:
        def fail(*_args, **_kwargs):
            raise score_log.PublicationError("server did not see artifact")

        patch.setattr(score_log, "publish", fail)
        assert score_log.main(complete) == 3
    assert client.get_run(rid).info.status == "FAILED"
    assert score_log.main(complete) == score_log.main(complete) == 0
    assert score_log.main([*common, "--check"]) == 0
    assert score_log.main([arg if arg != EXPORT else OTHER_EXPORT for arg in complete]) == 3
    assert [run.info.run_id for run in client.search_runs([exp.experiment_id])] == [rid]
    assert len(client.get_metric_history(rid, "score.answers.hit")) == 1
