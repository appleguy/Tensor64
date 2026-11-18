import pytest

from audit_retained_sdf import ENV, parse_sdf

SOURCE = "n64_pi_ad[0]_MGIOL"
PAD = r"n64_pi_ad\[0\]_I"
MG = r"n64_pi_ad\[0\]_MGIOL"
EDGE = r"(1:2:3)(2:3:4)"
CONNECT = rf"(INTERCONNECT {MG}/IN SLICE1/M0 {EDGE})"
INGRESS = rf"(INTERCONNECT {PAD}/PADDI {MG}/DI {EDGE})"


def fixture():
    return "\n".join([
        "(DELAYFILE", *(f"  ({k} {v})" for k, v in ENV.items()),
        "  (CELL", f"    (INSTANCE {PAD})",
        "    (IOPATH n64piad0 PADDI (1007:1069:1132)(1007:1069:1132))",
        "  )", "  (CELL", "    (INSTANCE)", "    " + INGRESS,
        CONNECT, rf"(INTERCONNECT {MG}/IN SLICE2/M0" + "\n (7:8:9)(10:11:12))",
        "  )", ")", "",
    ])


def test_escaped_source_two_sinks_both_transition_corners():
    row = parse_sdf(fixture(), {SOURCE})[SOURCE]
    assert row["sink_count"] == 2
    assert row["max_in_to_sink_ps"] == 12
    assert row["pad_iopath_ps"] == [[1007, 1069, 1132]] * 2
    assert row["paddi_to_di_ps"] == [[1, 2, 3], [2, 3, 4]]
    changed = parse_sdf(fixture().replace("SLICE2", "SLICE3"), {SOURCE})[SOURCE]
    assert row["sink_arcs_sha256"] != changed["sink_arcs_sha256"]


@pytest.mark.parametrize(("old", "new", "why"), [
    ("1ps", "10ps", "TIMESCALE"),
    (CONNECT, CONNECT + "\n" + CONNECT, "duplicate sink"),
    (CONNECT, CONNECT.replace(EDGE, "(1:2:3)"), "malformed"),
    (INGRESS, "", "incomplete"),
    (INGRESS, INGRESS.replace(PAD, "wrong_I"), "pad driver"),
    ("n64piad0 PADDI", "padout PADDI", "PADDI IOPATH"),
    (EDGE, "(2:1:3)(2:3:4)", "nonmonotonic"),
])
def test_reject_unbound_or_ambiguous_arcs(old, new, why):
    with pytest.raises(ValueError, match=why):
        parse_sdf(fixture().replace(old, new), {SOURCE})
