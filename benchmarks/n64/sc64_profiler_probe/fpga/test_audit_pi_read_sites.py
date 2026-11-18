from decimal import Decimal

import pytest

from audit_pi_read_sites import site


TRACE = """Preference: MAXDELAY NET "*n64_pi_read_ff[0]*" 0.931000 ns ;
            1 item scored, 1 timing error detected.
Error:     1.247ns delay on n64_top_inst.n64_pi_inst.n64_pi_read_ff[0] exceeds
           0.931ns delay constraint by 0.316ns
           1.247ns      IOL_B13A.IN to R25C9C.M0
Warning:   1.247ns is the maximum delay for this preference.
Lattice TRACE Report - Hold,
"""


def test_exact_route_endpoint():
    assert site(TRACE, Decimal("0.931")) == {
        "source": "IOL_B13A.IN", "sink": "R25C9C.M0", "delay_ps": 1247}


@pytest.mark.parametrize("old,new", [
    ("0.931000", "0.940000"), ("1 item", "2 items"),
    ("IOL_B13A", "IOL_B13B"), (".M0", ".M1"),
    ("[0] exceeds", "[1] exceeds"), ("1.247ns      ", "1.237ns      "),
    ("1.247ns      ", "1.2466ns     "),
    ("Lattice TRACE Report - Hold,", 'Preference: MAXDELAY NET "*n64_pi_read_ff[0]*" '),
])
def test_reject_wrong_endpoint_budget_or_score(old, new):
    with pytest.raises(ValueError):
        site(TRACE.replace(old, new), Decimal("0.931"))
