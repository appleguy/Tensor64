"""HOST arithmetic only. No hardware access, simulation, or measured samples."""
import json
import math
from pathlib import Path


def gain_from_time_reduction(fraction, reduction):
    return 100 * (1 / (1 - fraction * reduction) - 1)


rows = []
for sd in (0.0001, 0.001, 0.01, 0.05, 0.10):
    rows.append({
        "assumed_paired_log_sd_percent": 100 * sd,
        "n_5pct_time_reduction": max(7, math.ceil((3.5 * sd / -math.log(.95)) ** 2)),
        "n_20pct_time_reduction": max(7, math.ceil((3.5 * sd / -math.log(.80)) ** 2)),
        "n7_planning_mde_percent_time": 100 * (1 - math.exp(-3.5 * sd / math.sqrt(7))),
    })

scenarios = []
for pi in (5.3, 14.790):
    p, d1, d4 = 1 / pi, 1 / 306, 1 / 375.8
    f = d4 / (p + d4)
    scenarios.append({
        "pi_MBps": pi,
        "sp_4KiB_MBps": 375.8,
        "sp_share_serial_PI_plus_SP": f,
        "sp_5pct_time_reduction_token_gain_percent": gain_from_time_reduction(f, .05),
        "sp_20pct_time_reduction_token_gain_percent": gain_from_time_reduction(f, .20),
        "zero_sp_time_token_gain_percent": gain_from_time_reduction(f, 1),
        "sp_1KiB_to_4KiB_serial_token_gain_percent": 100 * ((p + d1) / (p + d4) - 1),
    })

out = {
    "classification": "ANALYTIC; computed on HOST; no new PHYS or SIM result",
    "sample_size_method": "Conservative planning approximation, n >= 7, paired log-time SD, 3.5 factor; not exact power or a confidence interval",
    "sample_sizes": rows,
    "nominal_tick_ns": 1e9 / 46.875e6,
    "stock_row_delta_ns_per_two_address_iteration": 3.77 / 46.875e6 * 1e9,
    "stock_row_delta_ns_per_access_if_two_penalized_accesses": 3.77 / 2 / 46.875e6 * 1e9,
    "historical_row_delta_ns_per_access": 449.89 - 369.31,
    "historical_conflict_to_hit_kernel_gain_percent": 100 * (449.89 / 369.31 - 1),
    "sp_1KiB_to_4KiB_throughput_gain_percent": 100 * (375.8 / 306 - 1),
    "sp_1KiB_to_4KiB_time_reduction_percent": 100 * (1 - 306 / 375.8),
    "sp_same_to_opposite_selector_gain_if_times_1p058_and_1p040": 100 * (1.058 / 1.040 - 1),
    "sp_time_penalty_5p8_implies_throughput_loss_percent": 100 * (1 - 1 / 1.058),
    "sp_throughput_loss_5p8_implies_recovery_gain_percent": 100 * (1 / .942 - 1),
    "cpu_64bit_to_32bit_throughput_ratio": 19.18 / 9.98,
    "cpu_1pct_token_share_width_change_gain_percent": 100 * (1 / (.99 + .01 / (19.18 / 9.98)) - 1),
    "serial_same_bytes_PI_SP_scenarios": scenarios,
    "run_budget_minutes": [15, 15, 15, 20, 20, 20, 20, 15, 20, 25, 25, 30],
}
out["run_budget_total_hours"] = sum(out["run_budget_minutes"]) / 60
assert len(out["run_budget_minutes"]) == 12
assert rows[-1]["n_5pct_time_reduction"] == 47
assert rows[-2]["n_5pct_time_reduction"] == 12
assert all(x["sp_20pct_time_reduction_token_gain_percent"] < x["zero_sp_time_token_gain_percent"] for x in scenarios)
assert math.isclose(out["stock_row_delta_ns_per_two_address_iteration"], 80.42666666666666)
dest = Path(__file__).with_name("calculations.json")
dest.write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
