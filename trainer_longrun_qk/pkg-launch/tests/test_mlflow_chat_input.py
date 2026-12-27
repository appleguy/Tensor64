import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from training import mlflow_hook


def test_concurrent_first_experiment_creation(tmp_path, monkeypatch):
    from mlflow.exceptions import MlflowException
    from mlflow.protos.databricks_pb2 import RESOURCE_ALREADY_EXISTS
    monkeypatch.delenv("T64_MLFLOW_OFFLINE", raising=False)
    client = Mock()
    existing = SimpleNamespace(experiment_id="27")
    client.get_experiment_by_name.side_effect = [None, existing, None]
    client.create_experiment.side_effect = MlflowException("sibling won", error_code=RESOURCE_ALREADY_EXISTS)
    assert mlflow_hook._experiment(client, "siblings", tmp_path) is existing
    client.create_experiment.assert_called_once_with("siblings")
    client.create_experiment.side_effect = MlflowException("connection failed")
    with pytest.raises(MlflowException, match="connection failed"):
        mlflow_hook._experiment(client, "siblings", tmp_path)


@pytest.mark.parametrize(("study", "reattached", "existing_name", "name", "with_receipts"), [
    ("n1-chat", False, None, "Tensor64 N1 chat pack", False),
    ("n1-chat", False, None, "Tensor64 N1 chat pack", True),
    ("n1-chat", True, "out", None, True),
    ("n1-chat", True, "Tensor64 N1 chat pack", None, True),
    ("n1-chat", True, None, "Tensor64 N1 chat pack", False),
    ("n1-compass", False, None, "out", True),
])
def test_training_dataset_entry(monkeypatch, study, reattached, existing_name, name, with_receipts):
    digest = "0123456789abcdef" * 4
    manifest = Path("synthetic/pack/out/manifest.json")
    monkeypatch.setattr(Path, "exists", lambda path: path == manifest)
    receipts = {"human chat": {"status": "verified", "refs": [
        {"kind": "producer_manifest", "sha256": digest, "id": "/local/path", "path": "/local/path"}]},
        "identity": {"status": "unresolved"},
        "facts_selection": {"status": "verified", "refs": [
            {"kind": "known_fact_score", "sha256": digest, "id": "a" * 32}]}}
    monkeypatch.setattr(Path, "read_bytes", lambda _: json.dumps(
        {"source_receipts": receipts} if with_receipts else {}).encode())

    file_digest = Mock(return_value=digest)
    monkeypatch.setattr(mlflow_hook, "sha256_file", file_digest)
    entities = SimpleNamespace(
        Dataset=SimpleNamespace,
        DatasetInput=lambda dataset, tags: SimpleNamespace(dataset=dataset, tags=tags),
        InputTag=lambda key, value: (key, value),
    )
    monkeypatch.setitem(sys.modules, "mlflow.entities", entities)
    client = Mock()
    previous = [SimpleNamespace(dataset=SimpleNamespace(name=existing_name, digest=digest[:32]))] if existing_name else []
    client.get_run.return_value = SimpleNamespace(inputs=SimpleNamespace(dataset_inputs=previous))

    mlflow_hook._identity(client, "run", SimpleNamespace(data=manifest.parent), {},
                          {"study": study}, None, reattached=reattached)

    file_digest.assert_called_once_with(manifest)
    client.set_tag.assert_any_call("run", "tensor64.manifest_sha256", digest)
    if name is None:
        client.log_inputs.assert_not_called()
    else:
        client.log_inputs.assert_called_once()
        item, = client.log_inputs.call_args.kwargs["datasets"]
        assert item.dataset.name == name
        assert item.dataset.digest == digest[:32]
        assert json.loads(item.dataset.source) == {"uri": str(manifest)}
        tags = dict(item.tags)
        if study == "n1-chat" and with_receipts:
            assert json.loads(tags.pop("tensor64.source_receipts")) == {
                "human chat": {"status": "verified", "refs": [
                    {"kind": "producer_manifest", "sha256": digest, "binding": "input_content_digest"}]},
                "identity": {"status": "unresolved"},
                "facts_selection": {"status": "verified", "refs": [
                    {"kind": "known_fact_score", "sha256": digest, "id": "a" * 32,
                     "binding": "input_path_list"}]}}
        assert tags == {"mlflow.data.context": "training", "tensor64.manifest_sha256": digest}
