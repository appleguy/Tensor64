import pytest

from audit_pi_read_neighbors import neighborhood


def fixture():
    d = "(100:200:300)(100:200:300)"
    local = "\n".join(f"(IOPATH {a} {b} {d})" for a, b in
                      (("CLK", "Q0"), ("CLK", "Q1"), ("A0", "F0"), ("D0", "F0")))
    arcs = [("pll/O", "sync/CLK"), ("pll/O", "sync/CLK"), ("sync/Q0", "sync/A0"),
            ("sync/Q0", "sync/M1"), ("sync/Q1", "sync/D0"), ("sync/Q1", "next/A0"),
            ("sync/Q1", "next/B0"), ("sync/F0", "out/A0"), ("sync/F0", "out/B0"),
            ("sync/F0", "out/C0")]
    root = "\n".join(f"(INTERCONNECT {a} {b} {d})" for a, b in arcs)
    return f"  (CELL\n    (INSTANCE sync)\n{local}\n  )\n  (CELL\n    (INSTANCE)\n{root}\n )"


def test_counts_repeated_clock_without_duplicating_logical_clock_driver():
    result = neighborhood(fixture(), "sync/M0")
    assert result["clock_annotation_records"] == 2
    assert list(result["clock_arrivals_ps"]) == ["pll/O"]
    assert result["intraslice_interconnect_ps"]["Q0->M1"][0] == [100, 200, 300]
    assert result["external_fanout"]["Q1"]["max_ps"] == 300
    assert result["external_fanout"]["Q0"]["max_ps"] is None


def test_refuses_conflicting_clock_and_changed_fanout():
    first = "(INTERCONNECT pll/O sync/CLK (100:200:300)"
    with pytest.raises(ValueError, match="conflicting"):
        neighborhood(fixture().replace(first, first.replace("300", "301"), 1), "sync/M0")
    with pytest.raises(ValueError, match="topology changed"):
        neighborhood(fixture().replace("sync/Q1 next/B0", "other/Q1 next/B0"), "sync/M0")
