from pathlib import Path
import subprocess

import pytest

from training.trace import bind, digest, lines, trim


def row(step):
    return f'{{"step": {step}}}\n'.encode()


def test_nested_trace_matches_complete_legacy_digest(tmp_path):
    parent, child, grandchild = (tmp_path / name for name in ("parent", "child", "grandchild"))
    parent.write_bytes(row(1) + row(2))
    bind(child, parent, 2)
    child.write_bytes(row(3) + row(4))
    bind(grandchild, child, 4)
    grandchild.write_bytes(row(5))
    parent.write_bytes(parent.read_bytes() + row(3) + b'partial')
    assert b"".join(lines(grandchild, 5, exact=True)) == b"".join(map(row, range(1, 6)))
    expected = subprocess.check_output(["zhash", "-"], input=b"".join(map(row, range(1, 6)))).split()[0]
    assert digest(grandchild, 5, saving=True).encode() == expected


def test_interrupted_child_restores_only_its_local_rows(tmp_path):
    parent, child = (tmp_path / name for name in ("parent", "child"))
    original = row(1) + row(2) + row(3)
    parent.write_bytes(original)
    bind(child, parent, 2)
    child.write_bytes(row(3) + b'{"step":')
    trim(child, 3)
    assert child.read_bytes() == row(3)
    assert parent.read_bytes() == original
    parent.write_bytes(b'{"step":1}\n' + row(2) + row(3))
    with pytest.raises(RuntimeError, match="pinned prefix"):
        trim(child, 3)
    assert child.read_bytes() == row(3)


@pytest.mark.parametrize("source", ["first", "middle"])
def test_altered_parent_rejected_before_first_row_and_on_save(tmp_path, source):
    first, middle, last = (tmp_path / name for name in ("first", "middle", "last"))
    first.write_bytes(b'{"step":1,"loss":1}\n' + row(2))
    bind(middle, first, 2)
    middle.write_bytes(b'{"step":3,"loss":1}\n' + row(4))
    bind(last, middle, 4)
    last.write_bytes(row(5))
    path = tmp_path / source
    path.write_bytes(path.read_bytes().replace(b'"loss":1', b'"loss":9'))
    with pytest.raises(RuntimeError, match="pinned prefix"):
        next(lines(last, 5, exact=True))
    with pytest.raises(RuntimeError, match="pinned prefix"):
        list(lines(last, 1))
    with pytest.raises(RuntimeError, match="pinned prefix"):
        digest(last, 5, saving=True)
    with pytest.raises(RuntimeError, match="pinned prefix"):
        bind(tmp_path / "new", last, 5)
    assert not (tmp_path / "new.parent.json").exists()


def test_nested_pin_checked_when_branch_precedes_parent_local_rows(tmp_path):
    first, middle, last = (tmp_path / name for name in ("first", "middle", "last"))
    first.write_bytes(row(1) + row(2))
    bind(middle, first, 2)
    middle.write_bytes(row(3))
    bind(last, middle, 1)
    last.write_bytes(b'{"step":2,"loss":0}\n')
    with first.open("ab") as f:
        f.write(row(3) + b'partial')
    with middle.open("ab") as f:
        f.write(row(4))
    assert list(lines(last, 2, exact=True)) == [row(1), last.read_bytes()]
    assert list(lines(last, 0)) == []
    # The outer pin covers only row 1. A reader must still check the inner pin.
    first.write_bytes(row(1) + b'{"step":2,"loss":9}\n')
    with pytest.raises(RuntimeError, match="pinned prefix"):
        digest(last, 2)
    with pytest.raises(RuntimeError, match="pinned prefix"):
        trim(last, 2)


def test_legacy_and_pre_first_update_restart(tmp_path):
    parent, child = (tmp_path / name for name in ("parent", "child"))
    parent.write_bytes(row(1) + b'torn')
    trim(parent, 1)
    bind(child, parent, 1)
    trim(child, 1)
    assert parent.read_bytes() == row(1)
    assert not child.exists()
    assert list(lines(child, 1)) == [row(1)]


def test_declared_rolling_parent_is_explicit(tmp_path):
    from training.recovery import RollingRecovery
    from training.identity import sha256_file

    parent = tmp_path / "step-00000002.ckpt"
    parent.write_bytes(b"pinned")
    out = tmp_path / "child/run/train4"
    lineage = dict(parent_step=2, parent_checkpoint_sha256=sha256_file(parent),
                   parent_run_id="old", parent_resolved_sha="recipe", parent_trainer_commit="old-code")
    resolved = dict(looks=[2, 4], run_id="child", lineage=lineage,
                    execution={"checkpoint_every": 2}, data={"global_rows": 2})
    with pytest.raises(RuntimeError, match="invalid parent path"):
        RollingRecovery(out, resolved, 4, parent)
    recovery = RollingRecovery(out, resolved, 4, parent, pinned=True)
    saved = dict(identity=dict(run_id="old", resolved_sha="recipe", trainer_commit="old-code"),
                 progress=[4, 2, 1, 1], recovery_stage=dict(run="old", start=0, stop=4))
    recovery.verify_loaded(saved)
    saved["recovery_stage"]["run"] = "other"
    with pytest.raises(RuntimeError, match="wrong pinned rolling checkpoint"):
        recovery.verify_loaded(saved)
    parent.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="checkpoint changed"):
        RollingRecovery(out, resolved, 4, parent, pinned=True)
