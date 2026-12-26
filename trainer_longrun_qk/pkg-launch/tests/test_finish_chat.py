"""Exercise the finish handoff with synthetic receipts and scores."""
import json

import pytest

from training import finish_chat as finish


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


@pytest.mark.parametrize("steps", [(490000, 490000), (229376, 335872)])
@pytest.mark.parametrize("winner", ["main", "facts"])
def test_compare_select_study(tmp_path, steps, winner):
    settings = {"parents": {}, "lr": 0.00016, "panel": str(tmp_path / "panel.json")}
    exports = {}
    for name, step, marker in zip(finish.FINISHES, steps, "ab", strict=True):
        root = tmp_path / name
        arm = write(root / "arm/resolved.json", {"run_id": marker * 64})
        report = root / "report.md"
        report.with_name("metrics.txt").write_text("".join(
            f"{key}.own_right=1\n{key}.other_reply_right=0\n"
            for key in ("zsre", "games", "friday", "untaught")))
        exports[name] = marker * 64
        receipt = dict(step=step, run_id=marker * 64, export_sha256=exports[name],
                       resolved_sha=finish.file_digest(arm), mlflow_run_id=marker * 32)
        write(root / "receipt.json", receipt)
        held = dict(export_sha256=exports[name], mlflow_run_id=marker * 32,
                    panel_sha256=finish.HELD_SHA, report=str(report))
        write(root / "held.json", held)
        write(root / "everyday.json", held)
        settings["parents"][name] = dict(run=str(root), save=str(root))
        if step != finish.FINISH_STEP:
            settings["parents"][name]["expected_step"] = step

    comparison = tmp_path / "comparison.json"
    finish.compare(tmp_path, comparison, settings)
    if steps[0] != finish.FINISH_STEP:
        with pytest.raises(ValueError, match="490,000-step"):
            finish.compare(tmp_path, comparison)
    choice = write(tmp_path / "choice.json", dict(winner=winner, exports=exports, reason="fixture"))
    selected = tmp_path / "winner.json"
    finish.select(comparison, choice, selected)
    picked = finish.read_json(selected)
    study = tmp_path / "study.json"
    finish.write_study(picked, settings, tmp_path / "pack", study)
    result = finish.read_json(study)
    assert result["parent_step"] == steps[finish.FINISHES.index(winner)]
    assert result["parent_export_sha256"] == exports[winner]
    assert result["control_run_id"] == picked["mlflow_run_id"]
    assert result["lr"] == 0.00016

    for stale in (dict(step=1), dict(export_sha256="f"*64),
                  dict(training_run_id="f"*64), dict(mlflow_run_id="f"*32)):
        with pytest.raises(ValueError, match="identity changed"):
            finish.write_study(dict(picked, **stale), settings, tmp_path / "pack", study)

    wrong = "main" if winner == "facts" else "facts"
    write(tmp_path / winner / "everyday.json", finish.read_json(tmp_path / wrong / "everyday.json"))
    with pytest.raises(ValueError, match="different saves"):
        finish.compare(tmp_path, comparison, settings)


@pytest.mark.parametrize("with_receipts", [False, True])
def test_pack_replaces_the_folder_snakemake_made(tmp_path, monkeypatch, with_receipts):
    inputs = [write(tmp_path / name, {}) for name in ("a", "b", "c", "d")]
    winner = dict(export_sha256="a" * 64, mlflow_run_id="b" * 32)
    settings = dict(pack=dict(source=str(tmp_path), candidates=str(tmp_path), python="python",
                              megatron=str(tmp_path), rows=64, general=["g.jsonl"],
                              scratch=str(tmp_path / "scratch")))
    known = write(tmp_path / "known.json", dict(winner, inputs=list(map(str, inputs))))
    if with_receipts:
        settings["pack"]["source_receipts"] = [
            dict(label="human chat", kind="producer_manifest", path="/example/receipt.json")]
    monkeypatch.setenv("N1_SHARED_ROOT", str(tmp_path))

    def fake_flux(argv, **_):
        if with_receipts:
            assert f"--known-receipt {known}" in argv[-1]
            assert "--receipt 'human chat' producer_manifest /example/receipt.json" in argv[-1]
        else:
            assert "--known-receipt" not in argv[-1] and "--receipt" not in argv[-1]
        out = next((tmp_path / "scratch").glob("*/pack.*")) / "out"
        for name in finish.PACK_FILES:
            write(out / name, {})
        return type("Done", (), {"stdout": ""})

    monkeypatch.setattr(finish.subprocess, "run", fake_flux)
    pack = tmp_path / "study/pack"
    pack.mkdir(parents=True)
    finish.pack_study(winner, known, settings, pack)
    assert pack.is_symlink() and (pack / "manifest.json").is_file()
