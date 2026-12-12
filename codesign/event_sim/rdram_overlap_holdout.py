"""Apply U08's operation-level slowdown to a distinct archived PHYS run.

The Oct-28 control timings supply solo service, not overlap coefficients.
A PI transfer stayed active until the SP sequence finished in both geometry
arms, so this compare does not require an inferred completion fraction.
"""
import json

from .operation_model import Op, simulate

SOURCE = "docs/research_notes/2026-10-29_rdram_geometry_expansion_v1.md"
PI_SOLO, SP_SOLO = 830_852, 80_416  # CP0 Count, solo controls
PHYS_SP_DURING_PI = {"same_selector": 85_094, "opposite_selector": 83_653}


def score():
    result = simulate((Op("pi", PI_SOLO, "pi", memory="pi"),
                       Op("sp", SP_SOLO, "sp_dma", memory="sp_dma")))
    predicted = result.spans["sp"].end - result.spans["sp"].start
    assert result.memory_overlap[("pi", "sp_dma")] == predicted
    cases = {}
    for case, phys in PHYS_SP_DURING_PI.items():
        cases[case] = {
            "sim_sp_count": predicted,
            "phys_sp_count": phys,
            "wall_error_pct": 100*(predicted/phys-1),
            "sim_sp_exposed_over_solo_count": predicted-SP_SOLO,
            "phys_sp_exposed_over_solo_count": phys-SP_SOLO,
            "exposed_penalty_error_pct": 100*((predicted-SP_SOLO)/(phys-SP_SOLO)-1),
        }
    return dict(evidence="SIM U08 transfer to held-out PHYS 152-case RDRAM probe",
                calibration_source="docs/CODESIGN_EXECUTION_CURSOR.md U08 (Oct 9)",
                source=SOURCE, pi_solo_count=PI_SOLO, sp_solo_count=SP_SOLO,
                limits="Only SP busy window predicted. Includes benchmark loop work in control. No prediction of address-specific cost or claim of compiled-kernel fit.",
                cases=cases)


if __name__ == "__main__":
    print(json.dumps(score(), indent=2))
