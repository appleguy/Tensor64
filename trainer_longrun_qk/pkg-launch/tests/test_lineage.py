"""CPU-only tests for lineage resume, SplicedRows and splice data wiring."""
from __future__ import annotations

import hashlib
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from training.lineage import (
    DEFAULT_SCHEDULE_TAIL,
    LINEAGE_DROPPED,
    SplicedRows,
    check_lineage_identity,
    check_schedule_tail,
    load_overlay,
    load_splice,
    splice_digest,
    validate_lineage,
    validate_schedule_tail,
    validate_splice_spec,
)


def ident():
    return {
        "run_id": "1" * 64,
        "arm": "ctrl",
        "graph_sha": "2" * 64,
        "binding_sha": "3" * 64,
        "resolved_sha": "4" * 64,
        "commit": "5" * 40,
        "data_sha": "6" * 64,
        "trainer_commit": "7" * 40,
        "trainer_tag": "v1",
        "data_digest": "8" * 64,
        "seed": 20261226,
        "torch": "2.16.0",
        "engine": "keras",
        "sources": {"trainer": "9" * 64, "l1": "a" * 64},
        "kd": {"config_sha256": "b" * 64},
    }


def lineage_of(saved):
    return {
        "parent_run_id": saved["run_id"],
        "parent_resolved_sha": saved["resolved_sha"],
        "parent_step": 425984,
        "parent_checkpoint_sha256": "c" * 64,
        "parent_trainer_commit": saved["trainer_commit"],
    }


def test_lineage_dropped_constant():
    assert LINEAGE_DROPPED == ("run_id", "resolved_sha", "binding_sha", "commit", "data_sha",
                               "trainer_commit", "trainer_tag", "data_digest")
    assert "binding_sha" in LINEAGE_DROPPED
    assert "lineage" not in LINEAGE_DROPPED


def test_distillation_prefix_is_pinned_only_for_parent_load():
    saved = ident()
    pin = saved["kd"]["config_sha256"]
    lineage = dict(lineage_of(saved), parent_step=256, parent_kd_config_sha256=pin)
    current = dict(saved, run_id="e"*64, resolved_sha="f"*64, lineage=lineage)
    del current["kd"]
    check_lineage_identity(saved, current, lineage)
    check_lineage_identity(current, current, lineage)
    for bad in [dict(saved, kd={"config_sha256": "a"*64}),
                dict(saved, data_digest="a"*64), dict(saved, data_sha="a"*64),
                dict(current, kd=saved["kd"]), dict(current, seed=42)]:
        with pytest.raises(RuntimeError):
            check_lineage_identity(bad, current, lineage)
    with pytest.raises(RuntimeError):
        check_lineage_identity(saved, current, dict(lineage_of(saved), parent_step=256))
    for change in (dict(schedule_tail=DEFAULT_SCHEDULE_TAIL), dict(parent_step=257),
                   dict(parent_kd_config_sha256="")):
        with pytest.raises(ValueError):
            validate_lineage(dict(lineage, **change))


def test_no_lineage_is_strict_equality():
    saved = ident()
    check_lineage_identity(saved, ident(), None)
    for key in list(saved):
        changed = ident()
        changed[key] = "different"
        with pytest.raises(RuntimeError):
            check_lineage_identity(saved, changed, None)
    with pytest.raises(RuntimeError):
        check_lineage_identity(saved, dict(ident(), extra=1), None)
    missing = ident()
    missing.pop("seed")
    with pytest.raises(RuntimeError):
        check_lineage_identity(saved, missing, None)


def test_lineage_parent_only_dropped_keys_may_differ():
    saved = ident()
    current = ident()
    current["run_id"] = "d" * 64
    current["resolved_sha"] = "e" * 64
    current["binding_sha"] = "9" * 64
    current["commit"] = "f" * 40
    current["data_sha"] = "0" * 64
    current["trainer_commit"] = "1" * 40
    current["trainer_tag"] = "v2"
    current["data_digest"] = "2" * 64
    lineage = lineage_of(saved)
    check_lineage_identity(saved, current, lineage)


def test_lineage_parent_only_binding_sha_diff_passes_and_real_change_raises():
    saved = ident()
    lineage = lineage_of(saved)
    current = ident()
    current.update(run_id="d" * 64, resolved_sha="e" * 64, binding_sha="a" * 64)
    check_lineage_identity(saved, current, lineage)
    for field in ("seed", "graph_sha", "arm", "torch"):
        changed = dict(current)
        changed[field] = changed[field] + 1 if isinstance(changed[field], int) else changed[field] + "-x"
        with pytest.raises(RuntimeError):
            check_lineage_identity(saved, changed, lineage)


def test_lineage_parent_current_may_carry_lineage_block():
    saved = ident()
    lineage = lineage_of(saved)
    current = ident()
    current.update(run_id="d" * 64, resolved_sha="e" * 64, lineage=lineage)
    check_lineage_identity(saved, current, lineage)


@pytest.mark.parametrize("field", [
    "seed", "sources", "torch", "engine", "kd",
])
def test_lineage_rejects_non_dropped_difference(field):
    saved = ident()
    lineage = lineage_of(saved)
    current = ident()
    current["run_id"] = "d" * 64
    current["resolved_sha"] = "e" * 64
    if field == "sources":
        current[field] = dict(current[field], l1="z" * 64)
    elif field == "kd":
        current[field] = {"config_sha256": "z" * 64}
    elif field == "seed":
        current[field] = current[field] + 1
    else:
        current[field] = current[field] + "-changed"
    with pytest.raises(RuntimeError):
        check_lineage_identity(saved, current, lineage)


def test_lineage_rejects_wrong_parent_fields():
    saved = ident()
    lineage = lineage_of(saved)
    current = dict(saved, run_id="d" * 64, resolved_sha="e" * 64)
    wrong_run = dict(lineage, parent_run_id="f" * 64)
    with pytest.raises(RuntimeError):
        check_lineage_identity(saved, current, wrong_run)
    wrong_sha = dict(lineage, parent_resolved_sha="f" * 64)
    with pytest.raises(RuntimeError):
        check_lineage_identity(saved, current, wrong_sha)


def test_lineage_missing_dropped_key_is_ok_and_extra_key_raises():
    saved = ident()
    lineage = lineage_of(saved)
    current = ident()
    saved.pop("trainer_tag")
    current.pop("data_digest")
    current["run_id"] = "d" * 64
    current["resolved_sha"] = "e" * 64
    check_lineage_identity(saved, current, lineage)

    saved2 = ident()
    lineage2 = lineage_of(saved2)
    current2 = dict(ident(), run_id="d" * 64, resolved_sha="e" * 64, extra_key=123)
    with pytest.raises(RuntimeError):
        check_lineage_identity(saved2, current2, lineage2)
    saved3 = ident()
    lineage3 = lineage_of(saved3)
    current3 = dict(ident(), run_id="d" * 64, resolved_sha="e" * 64)
    with pytest.raises(RuntimeError):
        check_lineage_identity(dict(saved3, extra_key=123), current3, lineage3)


def test_child_resume_uses_strict_identity_with_same_lineage():
    parent = ident()
    lineage = lineage_of(parent)
    child = ident()
    child.update(run_id="d" * 64, resolved_sha="e" * 64, lineage=lineage)
    check_lineage_identity(child, dict(child), lineage)

    with pytest.raises(RuntimeError):
        check_lineage_identity(child, dict(child, seed=child["seed"] + 1), lineage)

    other = dict(lineage, parent_step=450000)
    with pytest.raises(RuntimeError):
        check_lineage_identity(child, dict(child), other)
    with pytest.raises(RuntimeError):
        check_lineage_identity(dict(child, lineage=other), dict(child, lineage=other), lineage)


def _rows():
    rng = np.random.default_rng(4)
    base = rng.integers(-32768, 32767, size=(200, 5, 512), dtype=np.int16)
    return base


def test_spliced_rows_empty_overlay_matches_base():
    base = _rows()
    start = 100
    spliced = SplicedRows(base, np.empty((0, 5, 512), dtype=np.int16),
                          np.empty(0, dtype=np.int64), start)
    slices = [slice(0, 10), slice(95, 112), slice(150, 200), slice(None, None, 7),
              slice(199, 199), slice(200, 200), slice(-10, None), slice(None)]
    for key in slices:
        got = spliced[key]
        want = base[key]
        assert got.dtype == np.int16
        assert got.shape == want.shape
        assert np.array_equal(got, want)
    for key in (0, 99, 100, 150, 199, -1, -200):
        got = spliced[key]
        assert got.dtype == np.int16
        assert np.array_equal(got, base[key])


def test_spliced_rows_replaces_only_masked_positions():
    base = _rows()
    start = 100
    positions = np.array([100, 101, 140, 199], dtype=np.int64)
    rng = np.random.default_rng(5)
    overlay = rng.integers(-32768, 32767, size=(len(positions), 5, 512), dtype=np.int16)
    spliced = SplicedRows(base, overlay, positions, start)

    expected = base.copy()
    expected[positions] = overlay
    got = spliced[0:200]
    assert got.dtype == np.int16
    assert np.array_equal(got, expected)
    assert np.array_equal(spliced[0:start], base[0:start])
    assert np.array_equal(spliced[start - 6:start + 8], expected[start - 6:start + 8])
    assert np.array_equal(spliced[195:200], expected[195:200])
    assert np.array_equal(spliced[::3], expected[::3])
    for j, pos in enumerate(positions):
        assert np.array_equal(spliced[int(pos)], overlay[j])
        assert np.array_equal(spliced[int(pos) - 200], overlay[j])
    assert np.array_equal(spliced[99], base[99])
    assert np.array_equal(spliced[150], base[150])
    empty = spliced[7:7]
    assert empty.shape == (0, 5, 512) and empty.dtype == np.int16


def test_spliced_rows_bad_inputs_raise():
    base = _rows()
    pos = np.array([100, 120], dtype=np.int64)
    overlay = np.zeros((2, 5, 512), dtype=np.int16)
    bad_cases = [
        (np.zeros((2, 5, 512), dtype=np.int32), pos, 100),
        (np.zeros((2, 5, 511), dtype=np.int16), pos, 100),
        (np.zeros((2, 5), dtype=np.int16), pos, 100),
        (overlay, np.array([120, 100], dtype=np.int64), 100),
        (overlay, np.array([100, 100], dtype=np.int64), 100),
        (overlay, np.array([99, 120], dtype=np.int64), 100),
        (overlay, np.array([100, 200], dtype=np.int64), 100),
        (overlay, np.array([100.0, 120.0], dtype=np.float64), 100),
        (overlay, np.array([[100, 120]], dtype=np.int64), 100),
        (overlay, pos, -1),
        (overlay, pos, 201),
        (np.zeros((3, 5, 512), dtype=np.int16), pos, 100),
        (overlay, np.array([100, 120, 140], dtype=np.int64), 100),
    ]
    for rows, positions, start_row in bad_cases:
        with pytest.raises(ValueError):
            SplicedRows(base, rows, positions, start_row)
    with pytest.raises(TypeError):
        SplicedRows(base, overlay, pos, 100)[[1, 2]]
    with pytest.raises(IndexError):
        SplicedRows(base, overlay, pos, 100)[200]


def test_schedule_tail_validation_and_allowlist():
    assert validate_schedule_tail(None) is None
    assert validate_schedule_tail({"parent_step": 10}) is None
    lineage = {"parent_step": 425984, "schedule_tail": dict(DEFAULT_SCHEDULE_TAIL)}
    tail = validate_schedule_tail(lineage)
    assert tail == DEFAULT_SCHEDULE_TAIL and tail is not lineage["schedule_tail"]
    assert check_schedule_tail(lineage) == DEFAULT_SCHEDULE_TAIL
    assert check_schedule_tail(None) is None
    assert check_schedule_tail({"parent_step": 425984}) is None

    for kind in ("wsd-linear", "wsd-cosine", "wsd-exponential", "wsd-minus_sqrt", "wsd_sqrt"):
        for change in ({"kind": kind}, {"kind": kind, "decay_start": 442000},
                       {"kind": kind, "decay_start": 425984}, {"kind": kind, "decay_updates": 48000}):
            tail = dict(DEFAULT_SCHEDULE_TAIL, **change)
            line = {"parent_step": 425984, "schedule_tail": tail}
            assert validate_schedule_tail(line) == tail
            assert check_schedule_tail(line) == tail


@pytest.mark.parametrize("bad", [
    "not-a-dict",
    {"kind": "wsd-linear", "decay_start": 441000},
    {"kind": "wsd-linear", "decay_start": 441000, "decay_updates": 49000, "extra": 1},
    {"kind": "", "decay_start": 441000, "decay_updates": 49000},
    {"kind": "wsd-unknown", "decay_start": 441000, "decay_updates": 49000},
    {"kind": 3, "decay_start": 441000, "decay_updates": 49000},
    {"kind": "wsd-linear", "decay_start": 441000.0, "decay_updates": 49000},
    {"kind": "wsd-linear", "decay_start": True, "decay_updates": 49000},
    {"kind": "wsd-linear", "decay_start": 0, "decay_updates": 49000},
    {"kind": "wsd-linear", "decay_start": 441000, "decay_updates": 0},
    {"kind": "wsd-linear", "decay_start": 441000, "decay_updates": -1},
    {"kind": "wsd-linear", "decay_start": 100, "decay_updates": 49000},
])
def test_schedule_tail_bad_values_raise(bad):
    line = {"parent_step": 425984, "schedule_tail": bad}
    with pytest.raises(ValueError):
        validate_schedule_tail(line)
    with pytest.raises(ValueError):
        check_schedule_tail(line)


def test_schedule_tail_requires_parent_step():
    tail = dict(DEFAULT_SCHEDULE_TAIL)
    for line in ({"schedule_tail": tail}, {"parent_step": -1, "schedule_tail": tail},
                 {"parent_step": "425984", "schedule_tail": tail}):
        with pytest.raises(ValueError):
            validate_schedule_tail(line)


def test_validate_lineage_requires_exact_five_keys_and_types():
    good = lineage_of(ident())
    assert validate_lineage(None) is None
    assert validate_lineage(good) == good and validate_lineage(good) is not good
    with pytest.raises(ValueError):
        validate_lineage([])
    for key in list(good):
        missing = dict(good)
        missing.pop(key)
        with pytest.raises(ValueError):
            validate_lineage(missing)
        none_value = dict(good, **{key: None})
        with pytest.raises(ValueError):
            validate_lineage(none_value)
    bad_values = {
        "parent_run_id": ["", 1, None],
        "parent_resolved_sha": ["short", "g" * 64, 1],
        "parent_checkpoint_sha256": ["short", "0" * 63, "A" * 64],
        "parent_step": [True, -1, "425984", 1.0],
        "parent_trainer_commit": ["", 7, None],
    }
    for key, values in bad_values.items():
        for value in values:
            with pytest.raises(ValueError):
                validate_lineage(dict(good, **{key: value}))
    with pytest.raises(ValueError):
        validate_lineage(dict(good, extra=1))
    with pytest.raises(ValueError):
        validate_lineage(dict(good, schedule_tail=None))
    with pytest.raises(ValueError):
        validate_lineage(dict(good, schedule_tail={"kind": "bad",
                                                   "decay_start": 441000, "decay_updates": 49000}))


def test_validate_lineage_used_by_mlflow_and_schedule():
    from training import fit, mlflow_hook

    good = dict(lineage_of(ident()), schedule_tail=dict(DEFAULT_SCHEDULE_TAIL))
    resolved = {"optimizer": {"schedule": "wsd", "lr": 0.0016, "lr_final": 0.0,
                              "start_step": 1, "warmup": 256},
                "updates": 490000, "data": {}, "execution": {}, "env": {},
                "lineage": good}
    out = fit.learning_schedule(None, resolved)
    assert out["scheduler_args"]["lr_decay_style"] == "WSD"
    assert out["scheduler_args"]["max_lr"] == 0.0016
    assert out["schedule_tail"] == DEFAULT_SCHEDULE_TAIL
    malformed = dict(resolved, lineage=dict(good, parent_checkpoint_sha256=None))
    with pytest.raises(ValueError):
        fit.learning_schedule(None, malformed)
    with pytest.raises(ValueError):
        mlflow_hook.start(SimpleNamespace(), {}, malformed, {}, Path("."), 10, 1, False)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_splice_tree(tmp_path):
    base_dir = tmp_path / "base"
    overlay_dir = tmp_path / "overlay"
    base_dir.mkdir()
    overlay_dir.mkdir()
    rng = np.random.default_rng(7)
    train = rng.integers(-32768, 32767, size=(16, 5, 512), dtype=np.int16)
    train_path = base_dir / "train.npy"
    np.save(train_path, train)
    manifest = {"context": 512, "rows_per_step": 4, "steps": 4,
                "train": {"rows": 16, "sha256": _sha(train_path)}}
    manifest_path = base_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, sort_keys=True) + "\n")
    manifest_sha = _sha(manifest_path)
    positions = np.array([8, 10, 15], dtype=np.int64)
    planes = rng.integers(-32768, 32767, size=(3, 5, 512), dtype=np.int16)
    np.save(overlay_dir / "planes.npy", planes)
    np.save(overlay_dir / "positions.npy", positions)
    splice = {"base": str(base_dir), "base_manifest_sha": manifest_sha,
              "overlay": str(overlay_dir), "overlay_sha256": _sha(overlay_dir / "planes.npy"),
              "start_row": 8, "positions_sha256": _sha(overlay_dir / "positions.npy")}
    info = {"context": 512, "global_rows": 4, "micro_rows": 2, "path": str(base_dir)}
    resolved = {"data_sha": manifest_sha, "updates": 4, "data": info}
    return base_dir, overlay_dir, splice, info, resolved, train, planes, positions


def test_check_data_and_load_splice(tmp_path):
    from training.identity import check_data

    base_dir, overlay_dir, splice, info, resolved, train, planes, positions = _make_splice_tree(tmp_path)
    plain = check_data(base_dir, {"data": dict(info), "data_sha": resolved["data_sha"], "updates": 4})
    assert plain["manifest_sha"] == splice["base_manifest_sha"]
    assert "data_digest" not in plain

    info = dict(info, splice=splice)
    resolved = dict(resolved, data=info)
    facts = check_data(base_dir, resolved)
    assert facts["manifest_sha"] == splice["base_manifest_sha"]
    assert facts["rows"] == 16
    assert facts["data_digest"] == splice_digest(splice)

    assert validate_splice_spec(splice) == splice
    wrapped = load_splice(np.load(base_dir / "train.npy", mmap_mode="r"), splice)
    assert len(wrapped) == 16
    expected = train.copy()
    expected[positions] = planes
    assert np.array_equal(wrapped[0:16], expected)

    rows, pos = load_overlay(splice)
    assert np.array_equal(rows, planes) and np.array_equal(pos, positions)


def test_check_data_splice_failures(tmp_path):
    from training.identity import check_data

    base_dir, overlay_dir, splice, info, resolved, *_ = _make_splice_tree(tmp_path)
    info = dict(info, splice=dict(splice, base_manifest_sha="0" * 64))
    with pytest.raises(ValueError):
        check_data(base_dir, dict(resolved, data=info))
    info = dict(info, splice=dict(splice, overlay_sha256="0" * 64))
    with pytest.raises(ValueError):
        check_data(base_dir, dict(resolved, data=info))
    info = dict(info, splice=dict(splice, positions_sha256="0" * 64))
    with pytest.raises(ValueError):
        check_data(base_dir, dict(resolved, data=info))
    info = dict(info, splice=dict(splice, start_row=9))
    with pytest.raises(ValueError):
        check_data(base_dir, dict(resolved, data=info))


def test_mlflow_lineage_tags_mocked(monkeypatch, tmp_path):
    from training import mlflow_hook

    recorded = {}

    class FakeExperiment:
        def log_artifact(self, *args, **kwargs):
            pass

    class FakeLogger:
        def __init__(self, **kwargs):
            recorded["logger_kwargs"] = kwargs
            self.run_id = "mlflow-run-1"
            self.experiment = FakeExperiment()

        def log_hyperparams(self, params):
            recorded["params"] = params

    class FakeClient:
        def __init__(self, uri):
            self.uri = uri

        def get_experiment_by_name(self, name):
            return SimpleNamespace(experiment_id="exp-1", name=name)

        def search_runs(self, *args, **kwargs):
            return recorded.get("runs", [])

        def create_experiment(self, *args, **kwargs):
            pass

    lightning = types.ModuleType("lightning")
    lightning_pytorch = types.ModuleType("lightning.pytorch")
    lightning_loggers = types.ModuleType("lightning.pytorch.loggers")
    lightning_loggers.MLFlowLogger = FakeLogger
    lightning.pytorch = lightning_pytorch
    lightning_pytorch.loggers = lightning_loggers
    mlflow = types.ModuleType("mlflow")
    mlflow_tracking = types.ModuleType("mlflow.tracking")
    mlflow_tracking.MlflowClient = FakeClient
    mlflow.tracking = mlflow_tracking
    for name, module in (("lightning", lightning), ("lightning.pytorch", lightning_pytorch),
                         ("lightning.pytorch.loggers", lightning_loggers), ("mlflow", mlflow),
                         ("mlflow.tracking", mlflow_tracking)):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(mlflow_hook, "_import", lambda: mlflow)

    arm_dir = tmp_path / "arm"
    data_dir = tmp_path / "data"
    out = tmp_path / "out"
    arm_dir.mkdir()
    data_dir.mkdir()
    out.mkdir()
    arm = {"arm": "ctrl", "run_id": "1" * 64, "graph_sha": "2" * 64,
           "binding_sha": "3" * 64, "resolved_sha": "4" * 64,
           "revision": {"commit": "5" * 40, "data_sha": "6" * 64,
                        "trainer_commit": "7" * 40, "trainer_tag": "v1"}}
    lineage = lineage_of(ident())
    base_resolved = {"study": "ctrl", "seed": 1, "updates": 10, "data": {}, "optimizer": {},
                     "execution": {}, "env": {}}
    args = SimpleNamespace(arm_dir=arm_dir, data=data_dir, engine="keras", kd=None, resume=None)
    identity = {"data_digest": "8" * 64, "torch": "2.16.0"}

    logger = mlflow_hook.start(args, arm, dict(base_resolved, lineage=lineage), identity, out, 10, 1, True)
    assert logger.run_id == "mlflow-run-1"
    tags = recorded["logger_kwargs"]["tags"]
    assert recorded["logger_kwargs"]["experiment_name"] == "Tensor64 ctrl"
    assert tags["parent_run_id"] == lineage["parent_run_id"]
    assert tags["lineage_parent_step"] == str(lineage["parent_step"])
    assert tags["lineage_parent_checkpoint_sha256"] == lineage["parent_checkpoint_sha256"]

    with monkeypatch.context() as config:
        config.delenv("T64_MLFLOW_RUN_LABEL", raising=False)
        config.delenv("TENSOR64_ROLE", raising=False)
        config.setenv("TENSOR64_COMPARISON", "paired")
        for arch in ("h1", "k1", "s1", "s2", "s3", "s4"):
            resolved = dict(base_resolved, study="n1-compass", env={"T64_DENSE_ARCH": arch})
            mlflow_hook.start(args, arm, resolved, identity, out, 10, 1, True)
            assert recorded["logger_kwargs"]["run_name"] == (
                f"{arch.upper()} paired ctrl · train10 · attempt 1 · " + "1" * 12)
        config.setenv("TENSOR64_ROLE", "treatment")
        config.setenv("TENSOR64_COMPARISON", "s1.klm4k.kd256")
        label = mlflow_hook._run_name(arm, {"env": {"T64_DENSE_ARCH": "s1"}}, "train256", 1)
        assert label.startswith("S1 s1.klm4k.kd256 treatment · train256")
        assert arm["arm"] == "ctrl"

    recorded.clear()
    monkeypatch.setenv("T64_MLFLOW_RUN_LABEL", "M1 anchored")
    mlflow_hook.start(args, arm, base_resolved, identity, out, 10, 1, True)
    plain_tags = recorded["logger_kwargs"]["tags"]
    assert recorded["logger_kwargs"]["run_name"] == "M1 anchored · train10 · attempt 1 · " + "1" * 12
    assert "parent_run_id" not in plain_tags
    assert "lineage_parent_step" not in plain_tags
    assert "lineage_parent_checkpoint_sha256" not in plain_tags

    recorded["runs"] = [SimpleNamespace(info=SimpleNamespace(status="RUNNING", run_id="existing"),
                                        data=SimpleNamespace(tags={"tensor64.attempt": "2"}))]
    mlflow_hook.start(args, arm, base_resolved, identity, out, 10, 1, True)
    assert recorded["logger_kwargs"]["run_id"] == "existing"
    assert recorded["logger_kwargs"]["run_name"] is None


def test_on_load_checkpoint_path_on_cpu_toy(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("lightning")
    from training.module import FullN1

    parent = ident()
    parent.pop("kd")  # no KD adapter in this toy path
    lineage = lineage_of(parent)
    ckpt_path = tmp_path / "step-00000005.ckpt"
    ckpt_path.write_bytes(b"toy-parent-checkpoint")
    lineage = dict(lineage, parent_checkpoint_sha256=hashlib.sha256(ckpt_path.read_bytes()).hexdigest())
    child = ident()
    child.pop("kd")
    child.update(run_id="d" * 64, resolved_sha="e" * 64, lineage=lineage)

    rows = 2
    data = np.arange(20 * 5 * 512, dtype=np.int16).reshape(20, 5, 512)
    cursor, step = 10, 5
    digest = hashlib.sha256(np.asarray(data[cursor:cursor + rows]).tobytes()).hexdigest()
    loader_rng = torch.Generator().manual_seed(1).get_state()

    def make_fake(identity, lineage_block, resume_path):
        return SimpleNamespace(
            identity=identity,
            lineage=lineage_block,
            kd=None,
            recovery=None,
            stop_at=10,
            output=tmp_path,
            trainer=SimpleNamespace(is_global_zero=False,
                                    strategy=SimpleNamespace(barrier=lambda: None)),
            sparse=SimpleNamespace(load_state_dict=lambda state: None),
            loader_generator=torch.Generator().manual_seed(123),
            loader_seed=20261226,
            resume_path=resume_path,
            restart=None,
            progress={"cursor": 0, "step": 0, "live": 0, "supervised": 0},
            data=data,
            rows=rows,
            next_batch_digest=lambda c: hashlib.sha256(
                np.asarray(data[c:c + rows]).tobytes()).hexdigest(),
        )

    def checkpoint_for(identity):
        return {"n1": {
            "identity": dict(identity),
            "progress": [cursor, step, 4, 3],
            "sparse": {},
            "rng": torch.get_rng_state(),
            "cuda_rng": torch.get_rng_state(),
            "cuda_rng_all": None,
            "loader_rng": loader_rng,
            "next_batch": digest,
        }}

    fake = make_fake(child, lineage, ckpt_path)
    FullN1.on_load_checkpoint(fake, checkpoint_for(parent))
    assert fake.progress == {"cursor": cursor, "step": step, "live": 4, "supervised": 3}

    fake = make_fake(dict(child, seed=child["seed"] + 1), lineage, ckpt_path)
    with pytest.raises(RuntimeError):
        FullN1.on_load_checkpoint(fake, checkpoint_for(parent))

    fake = make_fake(child, lineage, ckpt_path)
    FullN1.on_load_checkpoint(fake, checkpoint_for(child))

    other = dict(lineage, parent_step=450000)
    fake = make_fake(dict(child, lineage=other), other, ckpt_path)
    with pytest.raises(RuntimeError):
        FullN1.on_load_checkpoint(fake, checkpoint_for(child))

    bad_lineage = dict(lineage, parent_checkpoint_sha256="0" * 64)
    fake = make_fake(dict(child, lineage=bad_lineage), bad_lineage, ckpt_path)
    with pytest.raises(RuntimeError, match="lineage parent checkpoint"):
        FullN1.on_load_checkpoint(fake, checkpoint_for(parent))

    # M1: no silent skip when the parent checkpoint path is absent.
    fake = make_fake(child, lineage, None)
    with pytest.raises(RuntimeError, match="requires a parent checkpoint path"):
        FullN1.on_load_checkpoint(fake, checkpoint_for(parent))

    # Dropping the teacher is permitted only when the declared prefix ended.
    from training.kd_identity import END_SENTINEL
    kd = ident()
    pin = dict(lineage, parent_step=256, parent_kd_config_sha256=kd["kd"]["config_sha256"])
    step, rows = 256, 64
    cursor = step * rows
    data = np.arange(cursor + rows, dtype=np.int16)
    fake = make_fake(dict(child, lineage=pin), pin, ckpt_path)
    fake.stop_at = 8192
    saved = checkpoint_for(kd)
    saved["n1"]["next_batch"] = fake.next_batch_digest(cursor)
    saved["n1"]["kd"] = dict(cursor=cursor, next_chunk_sha256=END_SENTINEL(cursor))
    FullN1.on_load_checkpoint(fake, saved)
    assert fake.progress["cursor"] == 16384 and fake.progress["step"] == 256
    fake.sparse = SimpleNamespace(load_state_dict=lambda *_: pytest.fail("loaded unfinished KD"))
    saved["n1"]["kd"]["next_chunk_sha256"] = "a"*64
    with pytest.raises(RuntimeError, match="finished KD prefix"):
        FullN1.on_load_checkpoint(fake, saved)

    # M1: malformed lineage (missing/None/extra) fails through the one validator.
    for bad in ({"parent_run_id": child["run_id"]},
                dict(lineage, parent_resolved_sha=None),
                dict(lineage, extra=1),
                dict(lineage, parent_checkpoint_sha256="not-a-digest")):
        with pytest.raises(ValueError):
            check_lineage_identity(ident(), dict(ident(), run_id="d" * 64), bad)
