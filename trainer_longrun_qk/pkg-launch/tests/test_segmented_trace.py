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


def test_legacy_and_pre_first_update_restart(tmp_path):
    parent, child = (tmp_path / name for name in ("parent", "child"))
    parent.write_bytes(row(1) + b'torn')
    trim(parent, 1)
    bind(child, parent, 1)
    trim(child, 1)
    assert parent.read_bytes() == row(1)
    assert not child.exists()
    assert list(lines(child, 1)) == [row(1)]
