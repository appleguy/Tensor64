"""Strict offline verifier and contention-rate reducer for W7 ROM A/B USB logs."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from statistics import median

FIELDS = re.compile(r"([A-Za-z0-9_]+)=([^,\s]+)")
P4_COMBOS = ("R", "Cm", "P", "R+Cm", "R+P", "Cm+P", "R+Cm+P")


def records(log: str, marker: str) -> list[dict[str, str]]:
    return [dict(FIELDS.findall(line)) for line in log.splitlines() if marker in line]


def p4_summary(rows: list[dict[str, str]]) -> dict:
    by_combo: dict[str, list[dict[str, str]]] = {name: [] for name in P4_COMBOS}
    for row in rows:
        if row.get("combo") in by_combo:
            by_combo[row["combo"]].append(row)
    rates: dict[str, dict[str, list[float]]] = {}
    for combo, combo_rows in by_combo.items():
        rates[combo] = {"R_cmds_per_tick": [], "Cm_bytes_per_tick": [], "P_bytes_per_tick": []}
        for row in sorted(combo_rows, key=lambda r: int(r.get("win", -1))):
            ticks = max(1, int(row.get("ticks", "0")))
            rates[combo]["R_cmds_per_tick"].append(int(row.get("r_cmds", "0")) / ticks)
            rates[combo]["Cm_bytes_per_tick"].append(int(row.get("cm_passes", "0")) * 65536 / ticks)
            rates[combo]["P_bytes_per_tick"].append(int(row.get("p_bytes", "0")) / ticks)

    comparisons = {
        "R_with_Cm": ("R+Cm", "R", "R_cmds_per_tick"),
        "R_with_P": ("R+P", "R", "R_cmds_per_tick"),
        "R_with_Cm_and_P": ("R+Cm+P", "R", "R_cmds_per_tick"),
        "Cm_with_R": ("R+Cm", "Cm", "Cm_bytes_per_tick"),
        "Cm_with_R_and_P": ("R+Cm+P", "Cm", "Cm_bytes_per_tick"),
        "Cm_with_P": ("Cm+P", "Cm", "Cm_bytes_per_tick"),
        "P_with_R": ("R+P", "P", "P_bytes_per_tick"),
        "P_with_Cm": ("Cm+P", "P", "P_bytes_per_tick"),
        "P_with_R_and_Cm": ("R+Cm+P", "P", "P_bytes_per_tick"),
    }
    pct: dict[str, dict] = {}
    for label, (combo, base, component) in comparisons.items():
        observations = []
        for i, value in enumerate(rates.get(combo, {}).get(component, [])):
            standalone = rates.get(base, {}).get(component, [])
            if i < len(standalone) and standalone[i] > 0:
                observations.append(round(100.0 * value / standalone[i], 3))
        pct[label] = {"percent_of_alone_by_window": observations,
                      "median_percent_of_alone": round(median(observations), 3) if observations else None}
    return {"windows": {name: by_combo[name] for name in P4_COMBOS},
            "rates_percent_of_single_component": pct}


def validate_capture(manifest: dict, log: str) -> tuple[bool, list[str]]:
    errors: list[str] = []
    rom = manifest.get("rom")
    if rom not in {"a", "b"}:
        return False, ["manifest rom must be a or b"]
    suffix = rom
    if manifest.get("schema") != "tensor64-w7-overlap-build-v1":
        errors.append("wrong manifest schema")
    if f"STATUS,w7_overlap_{suffix},passed" not in log or f"W7{suffix.upper()}_DONE,1" not in log:
        errors.append("missing pass status/done marker")
    if "T64HW,TRUNCATED" in log:
        errors.append("telemetry is truncated")
    if "ERROR," in log or "CRASH" in log:
        errors.append("capture contains error/crash")

    expected = manifest.get("expected", {})
    tok_rows = records(log, "T64BENCH,E2E_TOK,")
    seen: set[str] = set()
    for row in tok_rows:
        name = row.get("case", "")
        if row.get("rep") != "0" or row.get("i") != "0":
            continue
        seen.add(name)
        exp = expected.get(name)
        if exp is None:
            errors.append(f"unexpected case {name}")
            continue
        try:
            if int(row.get("id", "-1")) != int(exp["token_id"]):
                errors.append(f"{name}: wrong token id")
        except (KeyError, ValueError, TypeError):
            errors.append(f"{name}: malformed expected/observed token id")
        if row.get("crc", "").lower() != str(exp.get("logits_crc32", "")).lower():
            errors.append(f"{name}: wrong logits CRC")
    missing = set(manifest.get("case_ids", [])) - seen
    if missing:
        errors.append("missing cases: " + ",".join(sorted(missing)))

    if rom == "a":
        case_rows = records(log, "T64BENCH,W7_CASE,")
        decode = {r.get("case"): r for r in case_rows if r.get("rep") == "0" and r.get("scope") == "decode"}
        for name in manifest.get("case_ids", []):
            row = decode.get(name)
            if row is None:
                errors.append(f"{name}: missing decode instrumentation")
                continue
            if int(row.get("tokens", "0")) != 1:
                errors.append(f"{name}: decode tokens must be 1")
            if int(row.get("window_prints", "-1")) != 0:
                errors.append(f"{name}: output occurred in a timed window")
            if int(row.get("rdram_highwater_bytes", "0")) >= int(manifest.get("rdram_limit_bytes", 7597480)):
                errors.append(f"{name}: RDRAM high-water exceeds safety limit")
        for name, expected_counts in manifest.get("plan", {}).items():
            row = decode.get(name)
            if row is None:
                continue
            for field, value in expected_counts.items():
                if row.get(field) != str(value):
                    errors.append(f"{name}: {field}={row.get(field)} expected {value}")
    else:
        io_rows = records(log, "T64BENCH,X5_CASE_IO,")
        io_by_case = {r.get("case"): r for r in io_rows if r.get("rep") == "0"}
        for case in manifest.get("case_ids", []):
            row = io_by_case.get(case)
            if row is None:
                errors.append(f"{case}: missing X5_CASE_IO")
                continue
            for field in ("kernel_cache_ticks", "pre_dma_cache_ticks", "post_fence_cache_ticks"):
                try:
                    if int(row.get(field, "-1")) < 0:
                        errors.append(f"{case}: missing or invalid {field}")
                except ValueError:
                    errors.append(f"{case}: invalid {field}")
            for field, value in manifest.get("plan", {}).get(case, {}).items():
                if row.get(field) != str(value):
                    errors.append(f"{case}: {field}={row.get(field)} expected {value}")
            if int(row.get("max_dma_in_flight", "0")) != 1:
                errors.append(f"{case}: max_dma_in_flight != 1")
            if int(row.get("rdram_highwater_bytes", "0")) >= int(manifest.get("rdram_limit_bytes", 7597480)):
                errors.append(f"{case}: RDRAM high-water exceeds safety limit")
            if int(row.get("window_prints", "-1")) != 0:
                errors.append(f"{case}: output occurred in a timed window")
        p5 = io_by_case.get("p5_ring_irq")
        if p5 and int(p5.get("isr_issued", "0")) <= 0:
            errors.append("P5 did not issue from ISR")
        wins = records(log, "T64BENCH,W7_P4_WIN,")
        got = {(r.get("combo"), int(r.get("win", "-1"))) for r in wins}
        want = {(combo, win) for combo in P4_COMBOS for win in range(5)}
        if got != want or len(wins) != 35:
            errors.append(f"P4 requires exactly 7x5 distinct windows; found {len(wins)}")
        if any(int(r.get("window_prints", "-1")) for r in wins):
            errors.append("output occurred in a P4 timed window")
        done = records(log, "T64BENCH,W7_P4_DONE,")
        if not done or int(done[-1].get("window_prints", "-1")) != 0:
            errors.append("P4 missing a zero-print completion marker")
    return not errors, errors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--output", type=Path)
    a = ap.parse_args()
    manifest = json.loads(a.manifest.read_text())
    log = a.log.read_text(errors="replace")
    ok, errors = validate_capture(manifest, log)
    result = {"schema": "tensor64-w7-overlap-capture-v1", "passed": ok, "errors": errors}
    if manifest.get("rom") == "b":
        result["p4"] = p4_summary(records(log, "T64BENCH,W7_P4_WIN,"))
    data = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if a.output:
        a.output.write_text(data)
    print(data, end="")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
