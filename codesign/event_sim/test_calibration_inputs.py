"""Portable trace lookup cannot expand the frozen A/B/C calibration sets."""
import hashlib
from pathlib import Path

import pytest

from . import calibration_inputs as ci
from .calibration import permitted_rows


def test_frozen_sources(monkeypatch, tmp_path):
    files = ci.pins()
    assert len(files) == 28
    assert {p.name for p in files} == ci.CASES
    assert all(len(v) == 64 and not p.is_absolute() for p,v in files.items())
    p = ci.CANONICAL / next(iter(files))
    monkeypatch.delenv("T64_CALIBRATION_ROOT", raising=False)
    assert ci.calibration_csv(p) == p
    monkeypatch.setenv("T64_CALIBRATION_ROOT", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        ci.calibration_csv(p)
    for blocked in (p.with_name("p5_sd8_scheduled.csv"),
                    ci.CANONICAL / "extra/trace/p5_steady.csv", Path("trace/p5_steady.csv")):
        assert ci.calibration_csv(blocked) == blocked
    with pytest.raises(ValueError, match="forbids"):
        permitted_rows("p5_scheduled")


def test_canonical_mirror_identity(monkeypatch, tmp_path):
    rel = Path("test/trace/p5_steady.csv")
    source = ci.CANONICAL / rel
    f = tmp_path / rel
    f.parent.mkdir(parents=True)
    contents = b"fixture\n"
    monkeypatch.setenv("T64_CALIBRATION_ROOT", str(tmp_path))
    monkeypatch.setattr(ci, "pins", lambda: {rel:hashlib.sha256(contents).hexdigest()})
    f.write_bytes(contents)
    assert ci.calibration_csv(source) == f.resolve()
    from . import calibration
    monkeypatch.setattr(calibration, "_read", lambda p: p.read_bytes())
    paths, rows = permitted_rows("p5_steady", ci.CANONICAL, ["test"])
    assert paths == [source] and rows == [contents]
    f.write_bytes(contents + b"drift")
    with pytest.raises(ValueError, match="unverified"):
        ci.calibration_csv(source)
    other = tmp_path / "alternative"
    other.write_bytes(contents)
    f.unlink()
    f.symlink_to(other)
    with pytest.raises(ValueError, match="unverified"):
        ci.calibration_csv(source)


def test_v1_rate_isolation(monkeypatch, tmp_path):
    monkeypatch.setenv("T64_CALIBRATION_ROOT", str(tmp_path))
    v1 = ci.rate_pins()
    assert len(v1) == 10 and not v1.keys() & ci.pins().keys()
    assert {p.name for p in v1} == {"p5_sd8_hold_steady.csv", "p5_sd8_sched_steady.csv"}
    path = ci.CANONICAL/next(iter(v1))
    assert ci.calibration_csv(path) == path
    with pytest.raises(FileNotFoundError):
        ci.rate_csv(path)
    blocked = path.with_name("p5_steady.csv")
    assert ci.rate_csv(blocked) == blocked
    for rel in ci.pins():
        assert ci.rate_csv(ci.CANONICAL/rel) == ci.CANONICAL/rel
