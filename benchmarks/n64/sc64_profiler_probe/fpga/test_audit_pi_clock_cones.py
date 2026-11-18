import pytest

from audit_pi_clock_cones import CASES, audit, parse


def report(error_count=2, cap=1):
    return f"""Report level:    verbose report, limited to {cap} items per preference
Preference: FREQUENCY NET "clk" 100.000000 MHz ;
            42 items scored, {error_count} timing errors detected.
Error: The following path exceeds requirements by 0.100ns
   Source:         FF         Q              a/reg  (from clk +)
   Destination:    FF         Data in        b/reg  (to clk +)
   Delay:              10.000ns  (40.0% logic, 60.0% route), 2 logic levels.
      Data path A to B:
ROUTE         2     2.299      R7C39C.F1 to      R7C15C.D0 b/shared
                  --------
      Source Clock Path clock to A:
ROUTE         3     7.777      P.X to      Q.Y b/clock
Passed: The following path meets requirements by 0.056ns
   Source:         FF         Q              c/reg  (from clk +)
Preference: MAXDELAY NET "io" 1.0 ns ;
"""


def test_cap_and_pass_boundary():
    data = parse(report())
    assert data["setup_errors"] == 2
    assert data["errors_without_detail"] == 1
    assert data["paths"][0]["source"] == "a/reg"
    assert data["paths"][0]["violation_ps"] == 100


@pytest.mark.parametrize("errors,cap", [(2, 2), (0, 1)])
def test_reject_inconsistent_count(errors, cap):
    with pytest.raises(ValueError, match="TRACE cap"):
        parse(report(errors, cap))


def test_shared_data_arcs_do_not_include_clock_arcs():
    raw = report(cap=2)
    detail = raw[raw.index("Error:"):raw.index("Passed:")]
    data = parse(raw.replace("Passed:", detail + "Passed:"))
    assert data["distinct_logical_endpoint_pairs"] == 1
    assert [(x["count"], x["ps"]) for x in data["shared_route_arcs"]] == [(2, 2299)]


def test_hash_mismatch(tmp_path):
    trace = tmp_path / CASES["control"]
    trace.parent.mkdir(parents=True)
    trace.write_text(report())
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        audit(tmp_path)


def test_expansion_must_extend_same_paths_and_complete_details():
    from audit_pi_clock_cones import verify_expansion

    raw = report(cap=2)
    detail = raw[raw.index("Error:"):raw.index("Passed:")]
    full = parse(raw.replace("Passed:", detail + "Passed:"))
    original = parse(report())
    verify_expansion(original, full)
    with pytest.raises(ValueError, match="replicate"):
        verify_expansion(original, original)
    with pytest.raises(ValueError, match="replicate"):
        verify_expansion(original, {**full, "paths": [dict(full["paths"][0], source="other")]})
