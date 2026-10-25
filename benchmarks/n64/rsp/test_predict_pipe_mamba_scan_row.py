"""Checks for the registered Pipe prediction of the Mamba2 scan row loop."""
import importlib.util
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("predict_scan_row", HERE / "predict_pipe_mamba_scan_row.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
REGISTERED = HERE / "predictions_pipe_mamba_scan_row.json"
MNEMONIC = re.compile(r"^\s*([a-z][a-z0-9]*)\b")


def test_row_instruction_count_independent_of_pipe():
    body = mod.row_loop_listing(mod.SCAN.read_text())
    ops = [m.group(1) for line in body.splitlines()
           if (m := MNEMONIC.match(line.split("#", 1)[0])) and not line.strip().startswith(".")]
    assert len(ops) == 102
    assert ops.count("lqv") == 8 and ops.count("sqv") == 8 and ops.count("vsar") == 2
    assert ops.count("mfc2") == 16 and ops[-2:] == ["bnez", "nop"]


def test_registered_json_matches_regeneration():
    assert json.loads(REGISTERED.read_text()) == mod.predict()


def test_cycle_accounting_and_floor_ordering():
    pred = mod.predict()["predicted"]
    for entry in pred.values():
        assert entry["cycles"] == entry["single_issue"] + entry["dual_issue"] + sum(entry["stall_cycles"].values())
    layer = pred["layer_512_rows"]["cycles"]
    assert layer >= 38912, "prediction below the ideal-overlap floor"
    assert pred["tile_8_rows"]["rows"] == 8 and pred["layer_512_rows"]["rows"] == 512
