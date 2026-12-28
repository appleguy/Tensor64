"""Invented absolute Compass row IDs. No corpus or model needed."""
import struct

import numpy as np
import pytest

from n1data import educational, indexed, megatron
from training import identity, longrun


def test_both_input_manifests_are_trackable(tmp_path, monkeypatch):
    from types import SimpleNamespace as NS
    from unittest.mock import Mock
    from training import mlflow_hook

    logger = NS(experiment=Mock(), run_id="run", _t64_manifests=[])
    for name in ("base", "mix"):
        src = tmp_path / name / "manifest.json"
        src.parent.mkdir()
        src.write_text("{}")
        logger._t64_manifests.append(str(src))
    monkeypatch.setattr(mlflow_hook, "publish", Mock())
    mlflow_hook._publish_manifests(logger)
    assert [c.args[2] for c in logger.experiment.log_artifact.call_args_list] == [
        "manifest", "manifest/educational-mix"]
    data = NS(params={}, tags={"tensor64.manifest_sha256": "a"*64,
                               "tensor64.educational_mix_sha256": "b"*64})
    run = NS(data=data, inputs=NS(dataset_inputs=[]))
    for letter in "ab":
        if letter == "b":
            assert "does not match educational_mix" in mlflow_hook._reuse(run)
        run.inputs.dataset_inputs.append(NS(dataset=NS(digest=letter*32), tags=[
            NS(key="mlflow.data.context", value="training"),
            NS(key="tensor64.manifest_sha256", value=letter*64)]))
    assert "dataset input" not in mlflow_hook._reuse(run)


def fixture(folder, pairs):
    raw = b"".join(struct.pack("<II", *pair) for pair in pairs)
    table = folder / "pairs.u32le"
    table.write_bytes(raw)
    source = folder / "base"
    source.mkdir(exist_ok=True)
    identity.atomic_json(source / "manifest.json", dict(rows=640, steps=10, format=megatron.PACKING))
    sha = identity.sha256_file(source / "manifest.json")
    meta = dict(format="absolute-row-pairs-u32le-v1", compass_manifest_sha256=sha,
                replacement_interval=[128, 256], control_interval=[64, 320],
                reserved_interval=[320, 384], update_rows=64, replacements_per_update=4,
                recipient_domain="fineweb", donor_domain="cosmopedia", donor_interval=[384, 640],
                pair_count=len(pairs), pair_bytes=len(raw), pairs_sha256=identity.sha256_file(table))
    identity.atomic_json(folder / "manifest.json", meta)
    plan = dict(path=str(folder), manifest_sha256=identity.sha256_file(folder / "manifest.json"))
    return plan, dict(base_sha=sha, start=64, stop=320, rows=640)


PAIRS = [(i + batch * 64, 400 + i + 10 * batch) for batch in (2, 3) for i in range(4)]


def test_replacement_happens_before_megatron_read(tmp_path, monkeypatch):
    plan, args = fixture(tmp_path, PAIRS)
    swaps = educational.substitutions(plan, **args)
    reads = []

    class Dataset:
        def __len__(self):
            return 640

        def __getitem__(self, i):
            reads.append(i)
            return i

    monkeypatch.setattr(megatron, "planes", lambda i: i)
    data = megatron.MegatronRows(Dataset(), 640, substitutions=swaps)
    assert len(data) == 640
    for first in [64, 256, 320]:
        assert list(data[first:first+64]) == list(range(first, first+64))
    reads.clear()
    expected = [dict(PAIRS).get(i, i) for i in range(128, 256)]
    np.testing.assert_array_equal(data[128:256], expected)
    assert reads == expected and data[128] == 420 and data[-1] == 639
    np.testing.assert_array_equal(data[125:133], [125, 126, 127, 420, 421, 422, 423, 132])


@pytest.mark.parametrize("bad", [(64, 420), (192, 420), (128, 421), (128, 350),
                                  (128, 640), (256, 420), (196, 420)])
def test_no_boundary_imbalance_or_duplicate(tmp_path, bad):
    plan, args = fixture(tmp_path, [bad, *PAIRS[1:]])
    with pytest.raises(ValueError, match="distinct"):
        educational.substitutions(plan, **args)


def test_mix_identity_and_pins(tmp_path, monkeypatch):
    plan, args = fixture(tmp_path, PAIRS)
    source = tmp_path / "base"
    monkeypatch.setattr(indexed, "verify", lambda *a, **k: None)
    data = dict(path=str(source), packing=megatron.PACKING, order="native-shuffle", carry=0,
                educational_mix=dict(plan, start=64, stop=320))
    resolved = dict(data=data, data_sha=args["base_sha"], variant="ce", updates=10, looks=[1, 5],
                    lineage=dict(parent_step=1))
    facts = identity.check_data(source, resolved)
    assert facts["data_digest"] == plan["manifest_sha256"] and facts["replaced_rows"] == 8
    assert facts["manifest_sha"] == resolved["data_sha"]
    with pytest.raises(ValueError, match="independent"):
        longrun.Recipe(env={}, looks=[5], parent_step=None, checkpoint_every=1, educational_mix=plan)
    with pytest.raises(ValueError, match="control"):
        educational.substitutions(plan, **dict(args, stop=384))
    (tmp_path / "pairs.u32le").write_bytes(b"altered")
    with pytest.raises(ValueError, match="control"):
        identity.check_data(source, resolved)
    with pytest.raises(ValueError, match="manifest"):
        educational.substitutions(dict(plan, manifest_sha256="1"*64), **args)
