"""Translate validated whole V6 COST windows into existing build-wide image prices."""
from collections import Counter

from linked_pages_v8 import Q4S_ARTIFACTS, Q4_ROLES
from whole_v6_cost_receipt import COST_ROM, ROLES, partition


def _role_prices(phases):
    result = {}
    for role in ROLES:
        parts = Counter()
        calls = wall = 0
        for phase in phases:
            row = phase["cost"][role]
            calls += row["calls"]
            wall += row["wall"]
            parts.update(partition(row))
        # "In" is a CPU bracket inside release-to-observed-halt. No extra
        # concurrency credit, no subtraction of the clock probe or IMEM.
        result[role] = dict(calls=calls, wall=wall, parts=dict(parts),
                            physical_fold_overlap=(0, parts["cpu_fold_in_rsp_window"]))
    return result


def _affine(roles, profile):
    # eed5bc643 mixed V6 64-row Q4 strip. Eight tiles per 256-column slab.
    tiles = {r: roles[r]["calls"] * (16 if r == "down_q4" else 24) for r in Q4_ROLES}
    work = {}
    for trace in profile.values():
        digest = trace["source"].split("zhash=")[-1].split()[0]
        if (trace["engine"] != "rsp" or trace["uncertain_hazards"]
                or not trace["source"].endswith(" affine_group")
                or digest in work or digest not in {v[1] for v in Q4S_ARTIFACTS.values()}
                or type(trace["cycles"]) is not int or trace["cycles"] <= 0):
            raise ValueError("expected linked Q4 affine tile prices")
        work[digest] = {r: n * trace["cycles"] for r, n in tiles.items()}
    if len({trace["pairing"] for trace in profile.values()}) > 1:
        raise ValueError("mixed issue profiles")
    return work


def cost_options(receipt, profile, *, forecasts=None):
    """Produce planner options and role audit. Input is whole_v6_cost_receipt.validate output.

    Decode through STOP. Forecasts by digest must supply absolute PI, SD and
    other non-kernel ticks, plus either independent inclusive kernel wall or
    explicit transfer of the modeled affine delta with all else held fixed.
    For that transfer, cpu_windows can replace complete disjoint CPU windows
    by role. Missing clocks are unpriced. Transfers are sensitivities only.
    """
    if receipt["rom_zhash"] != COST_ROM or not receipt["physical"]:
        raise ValueError("expected instrumented physical V6 receipt")
    phases = receipt["phases"][2:]
    if not phases or receipt["ids"]["stop"] != 1 or len(phases) != receipt["ids"]["steps"]:
        raise ValueError("expected decode decisions through STOP")
    roles = _role_prices(phases)
    work = _affine(roles, profile)
    kernel = sum(r["wall"] for r in roles.values())
    wall = sum(p["ticks"] for p in phases)
    pi, sd = (sum(p["rail"][k] for p in phases) for k in ("pi", "sd"))
    reader = sum(op["reader"] for p in phases for op in p["operators"].values())
    if not pi + sd <= reader <= wall - kernel:
        raise ValueError("reader and kernel intervals do not close")
    # The instrumented link binds the paired digest for all six roles.
    base = Q4S_ARTIFACTS["qi"][1]
    forecasts = forecasts or {}
    if base in forecasts or not forecasts.keys() <= {v[1] for v in Q4S_ARTIFACTS.values()}:
        raise ValueError("expected forecasts only for alternate linked images")
    images = {}
    for _, digest in Q4S_ARTIFACTS.values():
        cycles = sum(work[digest].values()) if digest in work else None
        if digest == base:
            images[digest] = dict(rsp_cycles=cycles, kernel_ticks=kernel, pi_ticks=pi,
                sd_ticks=sd, other_ticks=wall-kernel-pi-sd, basis="COST observed")
            continue
        candidate = forecasts.get(digest, {})
        price = candidate.get("kernel_ticks")
        basis = "supplied inclusive forecast" if price is not None else "unknown"
        cpu = candidate.get("cpu_windows", {})
        if cpu and not candidate.get("transfer_affine_delta"):
            raise ValueError("cannot add CPU replacements to inclusive wall")
        if candidate.get("transfer_affine_delta"):
            if "kernel_ticks" in candidate:
                raise ValueError("choose one kernel price")
            basis = "affine delta sensitivity, remaining windows fixed"
            cpu_delta = 0
            for role, windows in cpu.items():
                for key, value in windows.items():
                    if (key not in ("cpu_issue", "cpu_fold_outside_rsp_window", "kv_cpu_window")
                            or type(value) is not int or value < 0):
                        raise ValueError("expected complete exclusive CPU window")
                    cpu_delta += value - roles[role]["parts"][key]
            if base in work and digest in work:
                # These services are nested. Never add the entire RSP time
                # to measured wall or charge the observed SP poll separately.
                delta = {r: (work[digest][r]-work[base][r])*3//4 for r in Q4_ROLES}
                # A faster trace cannot establish how much work is hidden.
                # Allow no credit beyond the observed non-fold SP bracket.
                if all(-delta[r] <= roles[r]["parts"]["cpu_sp_poll"] +
                        roles[r]["parts"]["rsp_window_unresolved"] for r in delta):
                    price = kernel + sum(delta.values()) + cpu_delta
        images[digest] = dict(rsp_cycles=cycles, kernel_ticks=price, basis=basis,
            **{k: candidate.get(k) for k in ("pi_ticks", "sd_ticks", "other_ticks")})
    model = dict(q4s_mask=(1 << len(Q4_ROLES))-1, images=images,
                 scope=f"{COST_ROM[:8]} {len(phases)} decode decisions including STOP")
    audit = dict(roles=roles, affine_cycles=work, reader_other=reader-pi-sd,
                 outside_reader_and_kernels=wall-reader-kernel, wall=wall,
                 physical_rsp_execution=None, autonomous_sp_dma=None,
                 pi_rsp_overlap=None, sd_rsp_overlap=None, clock_probe=receipt["cost_clock"])
    return dict(issue_incumbent="qi", issue_model=model), audit


def main():
    """Write --issue-model JSON to stdout and the accounting audit to stderr."""
    import argparse
    import json
    from pathlib import Path
    import sys

    parser = argparse.ArgumentParser()
    parser.add_argument("decoded", type=Path, help="validated COST decoded JSON object")
    parser.add_argument("linked", type=Path, help="linked-q4.json")
    parser.add_argument("--forecasts", type=Path, help="image digest to alternative terms")
    args = parser.parse_args()
    options, audit = cost_options(json.loads(args.decoded.read_text()),
        json.loads(args.linked.read_text())["conservative_v1"],
        forecasts=json.loads(args.forecasts.read_text()) if args.forecasts else None)
    print(json.dumps(audit, sort_keys=True), file=sys.stderr)
    print(json.dumps(options["issue_model"], indent=2))


if __name__ == "__main__":
    main()
