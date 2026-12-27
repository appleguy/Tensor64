"""Exercise the real scoring CLI against isolated MLflow stores."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys
from unittest.mock import MagicMock

from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
import numpy as np
import pytest

from training import finish_scores, score_log, score_submit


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
    Path("report").write_text("{}")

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
    rsync.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > arguments\ncat > selected\n')
    result = subprocess.run([sys.executable, "-B", score_log.__file__, *args],
                            check=True, text=True, capture_output=True)
    assert run_id(result, "probe", True) == rid
    assert (tmp_path / "selected").read_bytes() == b"score/probe/score.json\0"
    assert "--ignore-existing" in (tmp_path / "arguments").read_text().splitlines()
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


def test_native_reservation_survives_cancellation_and_uses_training_step(store, tmp_path, monkeypatch):
    client, exp = store
    rid = training_run(store, model="training", precision="unchanged")
    original = client.get_run(rid)
    item = dict(set="arc", model="fixture", work_id="arc.17", training_run_id=rid,
                export_sha=EXPORT, artifacts=["full.json"])
    reservations = score_submit.reserve([item])
    [(name, reserved, common)] = reservations
    assert (name, reserved) == ("arc", rid)
    assert score_submit.dispatch(client, reservations, 2000000000) == {"runs": [rid]}
    assert score_log.main([*common, "--check"]) == 3
    assert "tensor64.score.arc.checked_unix" not in client.get_run(rid).data.tags
    assert score_log.main([*common, "--begin", "--expect", "full.json"]) == 0
    with pytest.raises(ValueError, match="already bound"):
        score_submit.dispatch(client, reservations, 2000000000)

    result = tmp_path / "full.json"
    result.write_text("{}")
    # Existing native publishers only know the score set and export digest.
    args = ["--set", "arc", "--export-sha", EXPORT, "--metric", "acc=0.25",
            "--tag", "precision=bf16", "--artifact", str(result)]
    assert score_log.main(args[:-2]) == 3
    with monkeypatch.context() as m:
        def unavailable(*args, **kwargs):
            raise score_log.PublicationError("server missing artifact")
        m.setattr(score_log, "publish", unavailable)
        assert score_log.main(args) == 3
    held = client.get_run(rid)
    assert held.info.status == "FINISHED" and held.data.tags["tensor64.score.arc.status"] == "incomplete"
    assert score_log.main([*common, "--check"]) == 3
    assert score_log.main(args) == 0
    assert score_log.main([*common, *args[4:]]) == 0
    with monkeypatch.context() as m:
        def missing(*args, **kwargs):
            raise score_log.PublicationError("missing on the server")
        m.setattr(score_log, "verify", missing)
        assert score_log.main([*common, "--check"]) == 3
    assert "tensor64.score.arc.checked_unix" not in client.get_run(rid).data.tags
    assert score_log.main([*common, "--check"]) == 0
    with monkeypatch.context() as m:
        m.setattr(score_log, "publish", lambda *_a, **_k: pytest.fail("reopened checked artifacts"))
        assert score_log.main(args) == 0
        assert score_log.main([*args, "--metric", "acc=1"]) == 3
        result.write_text("different size")
        assert score_log.main(args) == 3
    held = client.get_run(rid)
    assert held.info.status == "FINISHED" and held.info.end_time == original.info.end_time
    assert held.data.tags["tensor64.score.arc.checked_unix"]
    assert held.data.tags["tensor64.score.arc.precision"] == "bf16"
    assert held.data.tags["precision"] == "unchanged" and held.data.tags["model"] == "training"
    assert held.data.tags["tensor64.slurm_job_id"] == "23"
    assert held.data.tags["tensor64.score.arc.slurm_job_id"] == "42"
    assert [p.step for p in client.get_metric_history(rid, "score.arc.acc")] == [17]
    assert [r.info.run_id for r in client.search_runs([exp])] == [rid]
    assert client.get_experiment_by_name(score_log.UNLINKED_EXPERIMENT) is None


def test_native_reservation_rejects_wrong_or_unsealed_receipts_and_collisions(store):
    client, _ = store
    common = ["--set", "long", "--work-id", "a", "--export-sha", EXPORT, "--tag", "model=x",
              "--begin", "--expect", "answers.json", "--training-run-id"]
    for rid in [training_run(store, digest=OTHER_EXPORT), training_run(store, status="RUNNING"),
                training_run(store, status="FAILED"), training_run(store, tag=score_log.LEGACY_EXPORT),
                training_run(store, **{"tensor64.scored.long": "1"})]:
        assert score_log.main([*common, rid]) == 3
        assert "tensor64.score.long.work_id" not in client.get_run(rid).data.tags
    rid = training_run(store)
    assert score_log.main([*common, rid]) == 0
    for key, wrong in [("--work-id", "b"), ("--export-sha", OTHER_EXPORT),
                       ("--expect", "another.json"), ("--tag", "model=y")]:
        args = [*common, rid]
        args[args.index(key) + 1] = wrong
        assert score_log.main(args) == 3
    assert client.get_run(rid).data.tags["tensor64.score.long.work_id"] == "a"
    assert client.get_experiment_by_name(score_log.UNLINKED_EXPERIMENT) is None


def test_split_store_checks_content_before_completion_on_check_and_on_replay(store, monkeypatch):
    from mlflow.utils import rest_utils
    from training import artifact_publish

    client, experiment = store
    rid = training_run(store)
    prefix = "tensor64.score.arc"
    name = "score/arc/result.json"
    original, stale = b'{"accuracy":0.9}', b'{"accuracy":0.1}'
    result = Path("result.json")
    result.write_bytes(original)
    common = ["--set", "arc", "--work-id", "arc.17", "--training-run-id", rid,
              "--export-sha", EXPORT, "--tag", "model=fixture"]
    complete = [*common, "--artifact", str(result), "--metric", "accuracy=0.9"]
    check = [*common, "--check"]
    assert score_log.main([*common, "--begin", "--expect", result.name]) == 0
    client.set_tag(rid, f"{prefix}.check_by_unix", "2000000000")

    # Keep all tracking operations real. Only the server's view of its separate
    # artifact disk differs from the MLflow file repository on this writer.
    server, transfers = {}, []

    def listing(_creds, endpoint, method, *, params, **kwargs):
        assert endpoint == "/api/2.0/mlflow/artifacts/list" and method == "GET"
        assert params == {"run_id": rid, "path": "score/arc"}
        response = MagicMock()
        response.json.return_value = {"files": [
            {"path": path, "file_size": len(data), "is_dir": False} for path, data in server.items()
        ]}
        return response

    def download(_creds, endpoint, method, *, params, stream, **kwargs):
        assert endpoint == "/get-artifact" and method == "GET" and stream
        assert params == {"run_uuid": rid, "path": name}
        response = MagicMock(status_code=200)
        response.__enter__.return_value = response
        response.iter_content.return_value = [server[name][:5], server[name][5:]]
        return response

    def transfer(_client, run_id, paths, *, replay, protect):
        assert run_id == rid and protect and not replay
        if paths:
            assert paths == [name]
            transfers.append(name)
            # A concurrent upload wins the first transfer, retaining same-size stale JSON.
            server.setdefault(name, stale if len(transfers) == 1 else original)

    monkeypatch.setattr(MlflowClient, "tracking_uri", property(lambda _: "https://tracking.example"))
    monkeypatch.setattr(rest_utils, "http_request_safe", listing)
    monkeypatch.setattr(rest_utils, "http_request", download)
    monkeypatch.setattr(artifact_publish, "_transfer", transfer)
    assert score_log.main(complete) == 3
    held = client.get_run(rid)
    assert held.info.status == "FINISHED" and held.data.tags[f"{prefix}.status"] == "incomplete"
    assert json.loads(held.data.tags[f"{prefix}.artifact_sha256"]) == {name: score_log.file_digest(result)}
    assert "tensor64.scored.arc" not in held.data.tags and not held.data.metrics
    assert score_log.main(complete) == 3 and transfers == [name]  # no overwrite
    result.write_bytes(stale)
    assert score_log.main(complete) == 3  # retry cannot adopt the server's stale bytes
    result.write_bytes(original)
    server.clear()  # operator resolved the conflict, replay missing output
    assert score_log.main(complete) == 0 and transfers == [name, name]
    server[name] = stale
    assert score_log.main(check) == 3
    assert f"{prefix}.checked_unix" not in client.get_run(rid).data.tags
    server[name] = original
    assert score_log.main(check) == score_log.main(complete) == 0
    checked = client.get_run(rid)
    assert checked.data.tags[f"{prefix}.checked_unix"]
    result.write_bytes(stale)
    assert score_log.main(complete) == 3  # same-size writer drift after check
    result.write_bytes(original)
    server[name] = stale
    assert score_log.main(complete) == score_log.main(check) == 3
    assert client.get_run(rid).data.tags == checked.data.tags
    assert [p.value for p in client.get_metric_history(rid, "score.arc.accuracy")] == [0.9]
    assert [run.info.run_id for run in client.search_runs([experiment])] == [rid]
    assert transfers == [name, name]


def test_offline_store_never_overwrites_changed_artifacts_or_checks_size_only(store, tmp_path):
    client, _ = store
    rid = training_run(store)
    common = ["--set", "test", "--work-id", "test.17", "--training-run-id", rid,
              "--export-sha", EXPORT, "--tag", "model=fixture"]
    source = tmp_path / "result.json"
    source.write_bytes(b'{"x":1}')
    assert score_log.main([*common, "--begin", "--expect", source.name]) == 0
    publish = [*common, "--artifact", str(source)]
    assert score_log.main(publish) == 0
    stored, = (tmp_path / "artifacts").glob(f"**/{rid}/artifacts/score/test/result.json")
    stored.write_bytes(b'{"x":2}')
    assert score_log.main([*common, "--check"]) == score_log.main(publish) == 3
    assert stored.read_bytes() == b'{"x":2}' and source.read_bytes() == b'{"x":1}'
    stored.write_bytes(source.read_bytes())
    assert score_log.main(publish) == score_log.main([*common, "--check"]) == 0
    tag = "tensor64.score.test.artifact_sha256"
    for identity in ("null", "{}", '{"wrong":"test"}'):
        client.set_tag(rid, tag, identity)
        assert score_log.main([*common, "--check"]) == 3
    client.delete_tag(rid, tag)
    assert score_log.main([*common, "--check"]) == 3
    assert client.get_run(rid).info.status == "FINISHED"
