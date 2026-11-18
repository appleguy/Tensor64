import pytest

from audit_pi_read_endpoint import LOGICAL, join


BASE = "n64_top_inst/n64_pi_inst/SLICE_99"


def fixture():
    sink = BASE.replace("/", r"\/") + "/M0"
    pins = ", ".join(f".{k}({v} )" for k, v in LOGICAL.items())
    netlist = f"  cell_type \\{BASE} ( {pins});\n"
    return {"sinks": {sink: [[1055, 1151, 1247]] * 2}}, netlist


def test_exact_endpoint_and_delta():
    result = join(*fixture())
    assert result["routed_sink"] == BASE + "/M0"
    assert result["worst_ps"] == 1247
    assert result["delta_from_booted_budget_ps"] == 316


def test_wrong_port_or_missing_or_duplicate_route_rejected():
    row, netlist = fixture()
    with pytest.raises(ValueError, match="Q0"):
        join(row, netlist.replace(".Q0(", ".Y0("))
    with pytest.raises(ValueError, match="ambiguous"):
        join(row, netlist + netlist)
    with pytest.raises(ValueError, match="single"):
        join({"sinks": {**row["sinks"], BASE + "/M0": [[1, 2, 3]] * 2}}, netlist)
