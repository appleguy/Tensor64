"""Strict offline verifier and reducers for W7 ROM A/B SRAM telemetry."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.verify_grouped_stream_physical import read_crc_checked_payload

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


def _rep0_by_case(log: str, marker: str, *, scope: str | None = None) -> dict[str, dict[str, str]]:
    rows = records(log, marker)
    selected = [r for r in rows if r.get("rep") == "0" and (scope is None or r.get("scope") == scope)]
    return {r.get("case", ""): r for r in selected if r.get("case")}


def _int_field(row: dict[str, str], field: str) -> int:
    try:
        value = int(row[field])
    except (KeyError, ValueError) as exc:
        raise ValueError(f"missing or invalid {field}") from exc
    if value < 0:
        raise ValueError(f"negative {field}")
    return value


def case_summary(text: str, rom: str | None = None) -> dict[str, dict]:
    """Reduce rep-0 E2E timings and per-case instrumentation to milliseconds."""
    if rom is None:
        rom = "a" if "T64BENCH,W7_CASE," in text else "b"
    if rom not in {"a", "b"}:
        raise ValueError("rom must be a or b")
    tokens = _rep0_by_case(text, "T64BENCH,E2E_TOK,")
    if rom == "a":
        instrumentation = _rep0_by_case(text, "T64BENCH,W7_CASE,", scope="decode")
        ms_fields = ("cache_ticks", "cpu_rows_ticks", "compute_ticks")
        count_fields = ("rsp_waits",)
    else:
        instrumentation = _rep0_by_case(text, "T64BENCH,X5_CASE_IO,")
        ms_fields = ("pi_wait_ticks", "pi_window_ticks", "post_fence_cache_ticks", "map_ticks",
                     "compute_ticks")
        count_fields = ("isr_issued", "poll_issued", "isr_completed", "poll_completed", "isr_stale")
    if not tokens or set(tokens) != set(instrumentation):
        missing = sorted(set(tokens) ^ set(instrumentation))
        raise ValueError("token/instrumentation cases differ" + (": " + ",".join(missing) if missing else ""))
    summaries: dict[str, dict] = {}
    for case, token in tokens.items():
        row = instrumentation[case]
        token_compute_ticks = _int_field(token, "compute_ticks")
        ticks_per_sec = _int_field(row, "ticks_per_sec")
        if ticks_per_sec == 0:
            raise ValueError(f"{case}: ticks_per_sec must be positive")
        ticks = _int_field(token, "ticks")
        summary = {"ms_per_decoded_token": ticks * 1000.0 / ticks_per_sec,
                   "compute_ticks": token_compute_ticks}
        detail = {}
        tick_fields = [field for field in row if field.endswith("_ticks")]
        if rom == "a":
            ms_fields = tuple(field for field in tick_fields if field.startswith("wait_")) + ("cache_ticks", "cpu_rows_ticks")
        for field in ms_fields:
            if field in row:
                detail[field.removesuffix("_ticks") + "_ms"] = _int_field(row, field) * 1000.0 / ticks_per_sec
        for field in count_fields:
            if field in row:
                detail[field] = _int_field(row, field)
        if rom == "a":
            detail["commands"] = {field: _int_field(row, field) for field in row if field.endswith("_cmds")}
        summary["decode" if rom == "a" else "io"] = detail
        summaries[case] = summary
    control = "ctrl_resident" if rom == "a" else "x5g3_ring_cr"
    if control not in summaries:
        raise ValueError(f"missing control case {control}")
    control_ms = summaries[control]["ms_per_decoded_token"]
    for summary in summaries.values():
        summary["delta_ms_vs_control"] = summary["ms_per_decoded_token"] - control_ms
    return summaries


def _load_capture(directory: Path) -> tuple[dict, str, dict | None, dict | None]:
    manifest = json.loads((directory / "manifest.json").read_text())
    strict_path = directory / "strict.json"
    strict = json.loads(strict_path.read_text()) if strict_path.exists() else None
    sram_path = directory / "capture/telemetry.sav"
    sram_meta = None
    if sram_path.exists():
        text, sram_meta = read_crc_checked_payload(sram_path.read_bytes())
    elif (directory / "telemetry.txt").exists():
        telemetry_path = directory / "telemetry.txt"
        text = telemetry_path.read_text()
    else:
        raise FileNotFoundError(f"{directory}: missing capture/telemetry.sav and telemetry.txt")
    ok, errors = validate_capture(manifest, text)
    if strict is not None and not strict.get("passed"):
        raise ValueError(f"{directory}: strict.json does not pass")
    if not ok:
        raise ValueError(f"{directory}: capture failed verification: {'; '.join(errors)}")
    if strict is None:
        strict = {"passed": True}
    return manifest, text, strict, sram_meta


def aggregate(directories: list[Path]) -> dict:
    if not directories:
        raise ValueError("aggregate requires at least one capture directory")
    captures = [_load_capture(path) for path in directories]
    roms = {item[0].get("rom") for item in captures}
    if len(roms) != 1 or next(iter(roms)) not in {"a", "b"}:
        raise ValueError("aggregate inputs must all be captures of the same ROM")
    rom = next(iter(roms))
    summaries = [case_summary(text, rom) for _, text, _, _ in captures]
    cases = set(summaries[0])
    if any(set(row) != cases for row in summaries[1:]):
        raise ValueError("aggregate captures have different case sets")
    result_cases = {}
    for case in sorted(cases):
        values = [row[case]["ms_per_decoded_token"] for row in summaries]
        deltas = [row[case]["delta_ms_vs_control"] for row in summaries]
        result_cases[case] = {"session_ms_per_decoded_token": values,
                              "median_ms_per_decoded_token": median(values),
                              "min_ms_per_decoded_token": min(values),
                              "max_ms_per_decoded_token": max(values),
                              "spread_ms_per_decoded_token": max(values) - min(values),
                              "median_delta_ms_vs_control": median(deltas)}
    result = {"schema": "tensor64-w7-overlap-aggregate-v1", "rom": rom,
              "evidence": "MEASURED-PHYS", "sessions": [str(p) for p in directories],
              "cases": result_cases}
    if rom == "b":
        p4_by_session = []
        for (_, text, strict, _), path in zip(captures, directories):
            p4 = (strict or {}).get("p4")
            if p4 is None:
                p4 = p4_summary(records(text, "T64BENCH,W7_P4_WIN,"))
            medians = {key: value["median_percent_of_alone"] for key, value in
                       p4["rates_percent_of_single_component"].items()}
            p4_by_session.append({"capture": str(path), "median_percent_of_alone": medians})
        keys = p4_by_session[0]["median_percent_of_alone"]
        if any(set(x["median_percent_of_alone"]) != set(keys) for x in p4_by_session):
            raise ValueError("P4 summaries differ across captures")
        result["p4"] = {"per_session": p4_by_session,
                        "median_percent_of_alone": {key: median(
                            [x["median_percent_of_alone"][key] for x in p4_by_session
                            if x["median_percent_of_alone"][key] is not None])
                            if all(x["median_percent_of_alone"][key] is not None for x in p4_by_session)
                            else None for key in keys}}
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path)
    source = ap.add_mutually_exclusive_group()
    source.add_argument("--sram", type=Path, help="T64HW02 SRAM image")
    source.add_argument("--text", type=Path, help="already-decoded telemetry text")
    ap.add_argument("--aggregate", type=Path, nargs="+")
    ap.add_argument("--output", type=Path)
    a = ap.parse_args()
    if a.aggregate:
        result = aggregate(a.aggregate)
        data = json.dumps(result, indent=2, sort_keys=True) + "\n"
        if a.output:
            a.output.write_text(data)
        print(data, end="")
        return
    if not a.manifest or not (a.sram or a.text):
        ap.error("single-capture mode requires --manifest and either --sram or --text")
    manifest = json.loads(a.manifest.read_text())
    sram_meta = None
    if a.sram:
        log, sram_meta = read_crc_checked_payload(a.sram.read_bytes())
    else:
        log = a.text.read_text(errors="replace")
    ok, errors = validate_capture(manifest, log)
    result = {"schema": "tensor64-w7-overlap-capture-v1", "passed": ok, "errors": errors}
    result["case_summary"] = case_summary(log, manifest["rom"]) if ok else {}
    if sram_meta is not None:
        result["sram_meta"] = sram_meta
    if manifest.get("rom") == "b":
        result["p4"] = p4_summary(records(log, "T64BENCH,W7_P4_WIN,"))
    data = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if a.output:
        a.output.write_text(data)
    print(data, end="")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
