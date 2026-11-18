import pytest

from score_pi_read_placement import COMPONENT, CONSTRAINT, NET0, TARGET, compare_prf, inspect_dump

PACKED = f"""    NC_COMP:42 - <{COMPONENT}>, site = {TARGET}
          pin 11 - M0: <{NET0}>
          Primitive REG0 = <n64_top_inst/n64_pi_inst/n64_pi_read_ff[1]>
    NC_COMP:43 - <unrelated>, site = R25C13D
"""


def test_mapped_sink_and_occupancy():
    result = inspect_dump(PACKED)
    assert result["site"] == TARGET
    assert result["known_occupants"] == {TARGET: COMPONENT, "R25C13D": "unrelated"}


@pytest.mark.parametrize("wrong", [
    PACKED.replace("M0:", "M1:"),
    PACKED.replace("REG0", "REG1"),
    PACKED.replace(COMPONENT, "wrong"),
    PACKED.replace("site = R25C13D", f"site = {TARGET}"),
])
def test_wrong_mapping_is_not_usable(wrong):
    with pytest.raises(ValueError):
        inspect_dump(wrong)


def test_exactly_one_prf_change():
    base = b"COMMERCIAL ;\n"
    compare_prf(base, base + CONSTRAINT)
    for bad in (base, base + CONSTRAINT * 2, b"BLOCK RESETPATHS ;\n" + base + CONSTRAINT):
        with pytest.raises(ValueError):
            compare_prf(base, bad)
