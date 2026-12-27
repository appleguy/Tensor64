"""No remote connection. Use a real MLflow client and intercept the transfer only."""
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
from urllib.parse import unquote, urlsplit
from unittest.mock import Mock

import pytest
from mlflow.tracking import MlflowClient
from training import artifact_publish as artifacts, mlflow_hook


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "client store"
    uri = (tmp_path / "tracking").as_uri()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    monkeypatch.setenv("T64_MLFLOW_ARTIFACT_HOST", "destination")
    monkeypatch.setenv("T64_MLFLOW_ARTIFACT_ROOT", str(root))
    monkeypatch.delenv("T64_MLFLOW_OFFLINE", raising=False)
    client = MlflowClient(tracking_uri=uri)
    exp = client.create_experiment("fixture", artifact_location=root.as_uri())
    rid = client.create_run(exp).info.run_id
    client.log_dict(rid, {}, "manifest/identity.json")
    send = Mock()
    monkeypatch.setattr(artifacts, "subprocess", SimpleNamespace(
        run=send, check_output=subprocess.check_output, CalledProcessError=subprocess.CalledProcessError))
    return client, rid, send


def test_selective_replay(run, monkeypatch):
    client, rid, send = run
    client.log_dict(rid, {}, "profile/paired.json")
    client.log_dict(rid, {}, "profile/kernels.json")
    monkeypatch.setattr("sys.argv", ["publish", rid, "profile/paired.json"])
    artifacts.main()
    args = send.call_args.args[0]
    assert args[-1] == "destination:" + args[-2]
    assert "-rtu" in args and "--delete" not in args
    assert send.call_args.kwargs == dict(input=b"profile/paired.json\0", check=True)
    with pytest.raises(artifacts.PublicationError):
        artifacts.publish(client, rid, ["../unrelated"])
    with pytest.raises(artifacts.PublicationError):
        artifacts.publish(client, rid, ["missing"])
    send.assert_called_once()


@pytest.mark.parametrize("mode", [[], ["--verify-only"]])
def test_score_cli_checks_original_digest_on_both_disks(run, monkeypatch, tmp_path, mode):
    from mlflow.utils import rest_utils

    client, rid, send = run
    name, tag = "score/arc.v1/result.json", "tensor64.score.arc.v1.artifact_sha256"
    original, stale = b'{"a":1}', b'{"a":2}'
    writer = Path(unquote(urlsplit(client.get_run(rid).info.artifact_uri).path)) / name
    writer.parent.mkdir(parents=True)
    writer.write_bytes(original)
    server = tmp_path / "server.json"
    server.write_bytes(stale)
    client.set_tag(rid, tag, json.dumps({name: artifacts.file_digest(writer)}))
    tracking = SimpleNamespace(get_run=client.get_run, tracking_uri="https://tracking.example")
    monkeypatch.setattr("mlflow.tracking.MlflowClient", lambda **kw: tracking)
    monkeypatch.setattr("sys.argv", ["publish", *mode, rid, name])

    def listing(*args, params, **kwargs):
        assert params == {"run_id": rid, "path": "score/arc.v1"}
        files = [{"path": name, "file_size": len(original), "is_dir": False}] if server.exists() else []
        return SimpleNamespace(json=lambda: {"files": files})

    monkeypatch.setattr(rest_utils, "http_request_safe", listing)
    monkeypatch.setattr(artifacts, "_server_digest", lambda *_: artifacts.file_digest(server))
    with pytest.raises(artifacts.PublicationError, match="content differs"):
        artifacts.main()
    send.assert_not_called()
    assert server.read_bytes() == stale
    server.write_bytes(original)
    artifacts.main()
    send.assert_not_called()
    if not mode:
        writer.write_bytes(stale)
        with pytest.raises(artifacts.PublicationError, match="content differs"):
            artifacts.main()
        server.unlink()
        with pytest.raises(artifacts.PublicationError, match="content differs"):
            artifacts.main()
        send.assert_not_called()
        writer.write_bytes(original)
        # Another client wins the race after preflight. A successful rsync exit
        # does not imply the final file has the expected contents.
        send.side_effect = lambda *args, **kw: server.write_bytes(stale)
        with pytest.raises(artifacts.PublicationError, match="content differs"):
            artifacts.main()
        assert "--ignore-existing" in send.call_args.args[0]
        server.unlink()
        send.reset_mock()
        send.side_effect = lambda *args, **kw: server.write_bytes(original)
        artifacts.main()
        send.assert_called_once()
        assert "--ignore-existing" in send.call_args.args[0]
        assert send.call_args.kwargs["input"] == name.encode() + b"\0"
    client.delete_tag(rid, tag)
    with pytest.raises(artifacts.PublicationError, match="digest"):
        artifacts.main()
    assert tag not in client.get_run(rid).data.tags


def test_score_recovery_rejects_subtree_and_points_to_original_work(run, monkeypatch):
    client, rid, send = run
    client.log_dict(rid, {"a": 1}, "score/arc/result.json")
    for name in ["score", "./score/arc", "score/arc/"]:
        monkeypatch.setattr("sys.argv", ["publish", rid, name])
        with pytest.raises(artifacts.PublicationError, match="score_log"):
            artifacts.main()
    send.assert_not_called()
    send.side_effect = OSError("failed")
    with pytest.raises(artifacts.PublicationError, match="training.score_log") as failure:
        artifacts._transfer(client, rid, ["score/arc/result.json"], protect=True)
    assert "training.artifact_publish" not in str(failure.value)


def test_native_store_and_server(run, monkeypatch):
    client, rid, send = run
    proxy = Mock()
    proxy.tracking_uri = client.tracking_uri
    proxy.get_run.return_value.info.artifact_uri = "mlflow-artifacts:/1/fixture/artifacts"
    artifacts.publish(proxy, rid, ["manifest"])
    monkeypatch.setenv("T64_MLFLOW_ARTIFACT_HOST", artifacts.socket.gethostname())
    artifacts.publish(client, rid, ["manifest"])
    send.assert_not_called()


def test_readback_rejects_writer_only_artifacts(monkeypatch):
    from mlflow.utils import rest_utils

    client = SimpleNamespace(tracking_uri="https://tracking.example")
    api = Mock()
    api.return_value.json.return_value = {"files": [{"path": "score/output.json", "file_size": 5,
                                                   "is_dir": False}]}
    monkeypatch.setattr(rest_utils, "http_request_safe", api)
    with pytest.raises(artifacts.PublicationError, match="score/output.json"):
        artifacts.publish(client, "existing-run", ["score/output.json"], sizes={"score/output.json": 10})
    artifacts.verify(client, "existing-run", ["score/output.json"], sizes={"score/output.json": 5})
    assert api.call_args.args[1:] == ("/api/2.0/mlflow/artifacts/list", "GET")
    assert api.call_args.kwargs["params"] == {"run_id": "existing-run", "path": "score"}


def test_profile_retry_uses_existing_run(run, tmp_path):
    client, rid, send = run
    out = tmp_path / "run"
    out.mkdir()
    logger = SimpleNamespace(experiment=client, run_id=rid, _t64_out=out)
    record = dict(mlflow_run_id=rid, seconds_per_update={"clean": 1}, tokens_per_second_clean=10)
    (tmp_path / "summary.json").write_text(json.dumps(record))
    for name in ("summary.md", "smi.csv", "trace.json.gz"):
        (tmp_path / name).touch()
    mlflow_hook._mark(out, rid, "not finished")
    send.side_effect = OSError("transfer failed")
    with pytest.raises(artifacts.PublicationError, match=rid):
        mlflow_hook.finish_profile(logger, tmp_path, record)
    assert (out / mlflow_hook.MARKER).exists()
    send.side_effect = None
    assert mlflow_hook.recover(out)
    assert not (out / mlflow_hook.MARKER).exists()
    assert client.get_run(rid).data.tags["tensor64.tracking"] == "complete"
    assert b"profile/trace.json.gz\0" in send.call_args.kwargs["input"]


def test_trainer_preserves_publication_settings(monkeypatch, tmp_path):
    import os
    from training import fit
    from n1stack import manifest

    l1 = tmp_path / "fixture_l1"
    monkeypatch.setattr(manifest, "verify_sources", lambda *a, **kw: {"model.py": manifest.S34_MODEL})
    monkeypatch.setattr(fit, "_LOADED", {})
    monkeypatch.setattr(fit, "import_module", lambda name: SimpleNamespace(__file__=str(l1 / "model.py")))
    monkeypatch.setattr(fit.sys, "path", list(fit.sys.path))
    monkeypatch.setattr(os, "environ", {"T64_MLFLOW_ARTIFACT_HOST": "destination",
                                      "T64_MLFLOW_ARTIFACT_ROOT": str(tmp_path),
                                      "T64_RAGGED_LAYOUT": "stale"})
    fit.load_trainer(l1, {}, False, trainer_commit="fixture")
    assert os.environ["T64_MLFLOW_ARTIFACT_HOST"] == "destination"
    assert os.environ["T64_MLFLOW_ARTIFACT_ROOT"] == str(tmp_path)
    assert "T64_RAGGED_LAYOUT" not in os.environ
