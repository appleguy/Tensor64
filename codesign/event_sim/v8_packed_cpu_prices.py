"""Packed-answer CPU donors for the Tick lowering, in CP0 Count."""

from bisect import bisect_left


def attention_count(live, attention_panel, cpu_operations):
    """Price one layer of FP16-KV grouped CPU attention without Q/K/V/O."""
    if not 1 <= live <= 128:
        raise ValueError("live length must be within c128")
    measured = {
        int(n): point["grouped"]["wall"]
        for n, point in attention_panel["cases"].items()
    }
    measured[24] = cpu_operations["grouped"]["median"]
    lengths = sorted(measured)
    hi = bisect_left(lengths, live)
    right = lengths[hi]
    if hi == 0 or right == live:
        grouped = measured[right]
    else:
        left = lengths[hi - 1]
        fraction = (live - left) / (right - left)
        grouped = measured[left] + fraction * (measured[right] - measured[left])
    return {
        "grouped": grouped,
        "rope_append_live24_proxy": cpu_operations["rope_append"]["median"],
        "oadd": cpu_operations["oadd"]["median"],
    }


def value_count(cpu_value_panel, packed_project_cases, *, backend, active_pi=False):
    """Price one 256-row V matrix at the matching decode donor geometry."""
    if backend == "cpu":
        decode = cpu_value_panel["clocks"]["t"]
        return {"project": 4 * decode["active" if active_pi else "idle"], "prep": 0}
    if backend not in ("rsp-a12", "rsp-a8") or active_pi:
        raise ValueError("unsupported V timing arm")
    first, reuse = (1, 2) if backend == "rsp-a12" else (6, 7)
    first_band, later_band = packed_project_cases[first], packed_project_cases[reuse]
    return {
        "project": first_band["hot"] + 3 * later_band["hot"],
        "prep": first_band["prep"],
    }
