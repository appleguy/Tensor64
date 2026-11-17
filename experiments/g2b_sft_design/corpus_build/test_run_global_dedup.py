from pathlib import Path

import pytest

from run_global_dedup import EXPECTED_CURRENT, collect_manifests


def _put(path: Path, value: str = "{}\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")
    return path


def test_collect_manifests_requires_candidates_and_prefers_fit(tmp_path: Path) -> None:
    root = tmp_path / "schema5"
    fit = _put(root / "fit" / "z.jsonl")
    nonfit = _put(root / "nonfit" / "a.jsonl")
    _put(root / "nonfit" / "current_p2" / "legacy.jsonl")
    _put(root / "fit" / "empty.jsonl", "")
    for name in EXPECTED_CURRENT:
        _put(root / "nonfit" / "current_mix" / name)

    expected = [fit, nonfit, *sorted(
        root / "nonfit" / "current_mix" / name for name in EXPECTED_CURRENT
    )]
    assert collect_manifests(root) == expected


def test_collect_manifests_rejects_incomplete_current_mix(tmp_path: Path) -> None:
    root = tmp_path / "schema5"
    (root / "fit").mkdir(parents=True)
    (root / "nonfit").mkdir()
    with pytest.raises(RuntimeError, match="current-mix tokenization incomplete"):
        collect_manifests(root)
