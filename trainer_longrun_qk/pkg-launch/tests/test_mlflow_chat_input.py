import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from training import mlflow_hook


@pytest.mark.parametrize(("study", "reattached", "existing_name", "name"), [
    ("n1-chat", False, None, "Tensor64 N1 chat pack"),
    ("n1-chat", True, "out", None),
    ("n1-chat", True, "Tensor64 N1 chat pack", None),
    ("n1-chat", True, None, "Tensor64 N1 chat pack"),
    ("n1-compass", False, None, "out"),
])
def test_training_dataset_entry(monkeypatch, study, reattached, existing_name, name):
    digest = "0123456789abcdef" * 4
    manifest = Path("synthetic/pack/out/manifest.json")
    monkeypatch.setattr(Path, "exists", lambda path: path == manifest)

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
        assert dict(item.tags) == {"mlflow.data.context": "training", "tensor64.manifest_sha256": digest}
