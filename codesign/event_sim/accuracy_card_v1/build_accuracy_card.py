#!/usr/bin/env python3
"""Build the evidence-scoped Tick SIM-vs-PHYS accuracy card.

This uses only existing score files, reports, and capture indexes. It does not
import or execute the event simulator and it does not start hardware work.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PRIVATE = Path("/Volumes/NVM/Tensor64-Private/working")
OUT = HERE / "card.json"

INPUTS = {
    "heldout_a": ROOT / "codesign/event_sim/results/heldout_a_stage_sched_score.json",
    "heldout_b": ROOT / "codesign/event_sim/results/heldout_b_g5l2_sched_score.json",
    "heldout_c": ROOT / "codesign/event_sim/results/heldout_c_a2_router_score.json",
    "pifast": ROOT / "codesign/event_sim/results/heldout_pifast_v2_g5l2_score.json",
    "sp_dma": ROOT / "codesign/event_sim/sp_dma_phys_v1.json",
    "cpu_report": ROOT / "docs/research_notes/2026-10-26_tick_cpu_stage_residual_refit_v1.md",
    "pi_index": PRIVATE / "heldout_x5_v6_pifast/captures/pifast_batch_v1.jsonl",
}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def rounded(value: float) -> float:
    """Keep stable, readable precision while avoiding binary-tail noise."""
    value = round(float(value), 9)
    return 0.0 if value == 0 else value


def ref(path: str, digest: str | None = None, **extra: Any) -> dict[str, Any]:
    result: dict[str, Any] = {"path": path}
    if digest:
        result["sha256"] = digest
    result.update(extra)
    return result


def make_anchor(
    name: str,
    sim: float,
    phys: float,
    unit: str,
    capture_refs: list[dict[str, Any]],
    **extra: Any,
) -> dict[str, Any]:
    return {
        "name": name,
        "sim_value": rounded(sim),
        "phys_value": rounded(phys),
        "error_sim_minus_phys": rounded(sim - phys),
        "unit": unit,
        "capture_refs": capture_refs,
        **extra,
    }


def summarize(
    family: str,
    unit: str,
    evidence_class: str,
    anchors: list[dict[str, Any]],
    comparison_kind: str,
    threshold_multiplier: float,
    **extra: Any,
) -> dict[str, Any]:
    errors = [float(a["error_sim_minus_phys"]) for a in anchors]
    count = len(errors)
    if count < 2:
        evidence_class = "uncalibrated"
    mean = rounded(sum(errors) / count) if count else None
    maximum = rounded(max(abs(e) for e in errors)) if count else None
    threshold = rounded(maximum * threshold_multiplier) if count else None
    return {
        "family": family,
        "unit": unit,
        "n_anchors": count,
        "signed_mean_error": mean,
        "max_abs_error": maximum,
        "evidence_class": evidence_class,
        "comparison_kind": comparison_kind,
        "minimum_resolvable_delta": threshold,
        "rankable": count >= 2,
        "anchors": anchors,
        **extra,
    }


def paired_e2e_anchors() -> list[dict[str, Any]]:
    a = read_json(INPUTS["heldout_a"])
    b = read_json(INPUTS["heldout_b"])
    c = read_json(INPUTS["heldout_c"])
    anchors: list[dict[str, Any]] = []

    for session in a["per_session"]:
        sim = a["frozen_sim_delta_ms_token"]
        phys = session["sched_minus_hold_ms_token"]
        captures = session["capture_sha256"]
        anchors.append(make_anchor(
            f"heldout-A:{session['session']}", sim, phys, "ms/token",
            [ref(captures[arm]["path"], captures[arm]["sha256"], arm=arm)
             for arm in ("hold", "sched")],
            comparison="sched_minus_hold",
        ))

    for session in b["sessions"]:
        sim = b["sim_sched_minus_hold_ms_token"]
        phys = session["sched_minus_hold_ms"]
        captures = session["captures"]
        anchors.append(make_anchor(
            f"heldout-B:{session['session']}", sim, phys, "ms/token",
            [ref(captures[arm]["path"], captures[arm]["sha256"], arm=arm)
             for arm in ("hold", "sched")],
            comparison="sched_minus_hold",
        ))

    for variant, sim_key in (("P2G", "P2G_vs_P1G"), ("P3p", "P3p_vs_P1G")):
        sim = c["judged_primary"][sim_key]["sim_delta_ms"]
        phys_rounds = c["physical_paired_deltas"][variant]["per_paired_round_ms"]
        base_captures = c["capture_inputs"]["P1G"]
        variant_captures = c["capture_inputs"][variant]
        for index, phys in enumerate(phys_rounds[:3]):
            captures = []
            for item in (base_captures[index], variant_captures[index]):
                captures.append(ref(item["path"], item.get("sha256"),
                                    session=item["session"], case=item["case"]))
            anchors.append(make_anchor(
                f"heldout-C:{variant}:r{index + 1}", sim, phys, "ms/token", captures,
                comparison=f"{variant}_vs_P1G",
            ))
    return anchors


def pi_anchors() -> list[dict[str, Any]]:
    scores = read_json(INPUTS["pifast"])
    index_by_label: dict[str, str] = {}
    for line in INPUTS["pi_index"].read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        index_by_label[row["label"]] = row["capture"]

    case_labels = {
        "p5_sd8_hold_steady": "fv3_r{round}",
        "p5_sd8_sched_steady": "fv3_r{round}",
        "p5_steady": "fv3_r{round}",
    }
    control_labels = {
        "p5_sd8_hold_steady": "cv3_r{round}",
        "p5_sd8_sched_steady": "cv3_r{round}",
        "p5_steady": "cv3_r{round}",
    }
    case_names = ("p5_sd8_hold_steady", "p5_sd8_sched_steady", "p5_steady")
    anchors = []
    for case_name in case_names:
        case = scores["cases"][case_name]
        for i, phys in enumerate(case["paired_all"], start=1):
            fast_label = case_labels[case_name].format(round=i)
            control_label = control_labels[case_name].format(round=i)
            if fast_label not in index_by_label or control_label not in index_by_label:
                raise KeyError(f"capture index missing {fast_label} or {control_label}")
            anchors.append(make_anchor(
                f"pifast:{case_name}:r{i}", case["SIM_delta"], phys, "ms/token",
                [ref(index_by_label[control_label], label=control_label, role="control"),
                 ref(index_by_label[fast_label], label=fast_label, role="fast")],
                comparison=f"{case_name}:paired fast/control effect",
            ))
    return anchors


def dma_anchors() -> list[dict[str, Any]]:
    table = read_json(INPUTS["sp_dma"])
    rom = table["roms"]["hide"]
    sessions = rom["sessions"]
    session_rows = list(sessions.items())
    if len(session_rows) != 2:
        raise ValueError(f"expected two hide-ROM fit sessions, got {len(session_rows)}")

    # sp_dma_term.fit() fits the five arm components using the mean across these
    # sessions. The held-out arms remain unused in the fit.
    avg_arm: dict[str, float] = {}
    for arm in ("pf8", "pf", "pfact", "pfhide", "pfout8"):
        avg_arm[arm] = sum(row["arm_minus_nodma"][arm]["mean_rsp_clk"]
                           for _, row in session_rows) / len(session_rows)
    issue128 = avg_arm["pfhide"] - avg_arm["pf"]
    out_per8 = avg_arm["pfout8"] - avg_arm["pf"]
    predicted = {
        "all": avg_arm["pf8"] + (avg_arm["pf"] - avg_arm["pf8"])
               + (avg_arm["pfact"] - avg_arm["pf"]) + issue128,
        "pfout": issue128,
        "prod": avg_arm["pf"] + issue128 + out_per8,
    }
    anchors = []
    for session_name, row in session_rows:
        arms = row["arm_minus_nodma"]
        heldout = {
            "all": arms["all"]["mean_rsp_clk"],
            "pfout": row["cause_deltas"]["output_128B_dma_pfout_minus_pf"]["mean_rsp_clk"],
            "prod": arms["prod"]["mean_rsp_clk"],
        }
        for arm_name in ("all", "pfout", "prod"):
            anchors.append(make_anchor(
                f"sp-dma:{session_name}:{arm_name}", predicted[arm_name], heldout[arm_name],
                "RSP clk / 2,048-MAC tile",
                [ref(str(PRIVATE / "rsp_dma_hide_probe" / session_name),
                     row["analysis_sha256"], session=session_name,
                     rom_sha256=rom["rom_sha256"], heldout_arm=arm_name)],
                comparison="held-out arm composition against pooled five-arm fit",
            ))
    return anchors


def cpu_anchors() -> list[dict[str, Any]]:
    report = INPUTS["cpu_report"].read_text(encoding="utf-8")
    values: dict[str, dict[str, tuple[float, float, float]]] = {"epilogue": {}, "head": {}}

    def number(value: str) -> float:
        return float(value.strip().replace("−", "-").replace("+", ""))

    for line in report.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) != 3 or cells[0] not in values:
            continue
        for width, cell in (("960", cells[1]), ("1152", cells[2])):
            parts = re.split(r"\s*/\s*", cell)
            if len(parts) == 3:
                values[cells[0]][width] = tuple(number(part) for part in parts)

    anchors = []
    sessions = {
        "960": ("20261025T190748Z_f960_r1", "20261025T191409Z_f960_r2"),
        "1152": ("20261025T183228Z_ap_r1", "20261025T183929Z_ap_r2"),
    }
    for width, ids in sessions.items():
        predicted = sum(values[stage][width][0] for stage in ("epilogue", "head"))
        physical = sum(values[stage][width][1] for stage in ("epilogue", "head"))
        reported_error = sum(values[stage][width][2] for stage in ("epilogue", "head"))
        # Use the source report's explicitly rounded component errors, avoiding
        # a second subtraction from its six-decimal predicted/actual columns.
        anchors.append({
            "name": f"cpu-tail-sample:width-{width}:epilogue+head",
            "sim_value": rounded(predicted),
            "phys_value": rounded(physical),
            "error_sim_minus_phys": rounded(reported_error),
            "unit": "ms/token",
            "capture_refs": [
                ref(str(PRIVATE / "heldout_x5_v6_aprime" / "captures" / capture),
                    session=capture)
                for capture in ids
            ],
            "comparison": "held-out exclusive residual-correction prediction; epilogue plus head only",
        })
    if len(anchors) != 2:
        raise ValueError("CPU report did not provide both width holdouts")
    return anchors


def uncalibrated_families() -> list[dict[str, Any]]:
    sc296 = PRIVATE / "physical-sc64/sco-296-tick-holdout-launch-halt-v1-upload-first-sourcefix"
    engram = PRIVATE / "t64q1/hardware/engram_microbench_20261014_223256/capture/telemetry.sav"
    return [
        summarize(
            "rsp_gemv_i4", "not established", "uncalibrated", [],
            "no matched production i4 GEMV Tick/PHYS pair", 0.0,
            exclusion_reason=(
                "SCO-296 is a scalar control-op RSP launch-to-HALT capture; it is not a production GEMV i4 anchor, "
                "and Tick's current GEMV body omits launch/poll overhead."
            ),
            related_evidence=[ref(str(sc296 / "parsed_capture.json"),
                                  "425e1ff53044a571d9a2047d4761e774229cd1ca07f1e4845b8e83a984431007",
                                  raw_usb_sha256="158c582d48060c436d68b779c29d8c8272b72bb525006567180e2e0b9afc5317")],
        ),
        summarize(
            "engram_read", "not established", "uncalibrated", [],
            "no matched Tick read-path prediction and physical microbench pair", 0.0,
            exclusion_reason=(
                "The physical read microbench has no same-scope prediction from the current Tick event simulator; "
                "other Engram model reports use a different simulator."
            ),
            related_evidence=[
                ref(str(engram), "07c285f710a380058a59fdd0b75cc04c198186c9ddcf3baea887ffbdf476e411",
                    trials=50, pi_fetch_coalesced_528b_p50_us=103, engram_e2e_step_p50_us=492),
                ref(str(engram.parent / "acceptance.json"),
                    "ec30cba4d46c932d9bb25bcff961d7a623441ecac0813dbde736da755cff92e2"),
            ],
        ),
    ]


def main() -> None:
    missing = [str(path) for path in INPUTS.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("required existing input missing: " + ", ".join(missing))

    e2e = paired_e2e_anchors()
    pi = pi_anchors()
    dma = dma_anchors()
    cpu = cpu_anchors()
    rows = [
        *uncalibrated_families(),
        summarize(
            "sp_dma", "RSP clk / 2,048-MAC tile", "heldout_composition_scoped", dma,
            "absolute per-configuration component composition", 2.0,
            scope=("Two PHYS sessions on the hide ROM; all/pfout/prod were withheld arms, but component fit and "
                   "held-out comparisons share those sessions. Additivity and output-direction symmetry are tested assumptions."),
        ),
        summarize(
            "pi_stream", "ms/token", "heldout_paired_delta_scoped", pi,
            "paired fast/control delta error", 1.0,
            scope="Three strict-passed round pairs per case across hold, sched, and steady PI workloads.",
            calibration_context=(
                "Fast PI physical rate was about 19.459 MB/s in the existing soak; this is context, not an independent "
                "error anchor. See docs/research_notes/2026-10-24_fast_pi_soak_v1.md."
            ),
        ),
        summarize(
            "cpu_tail_sample", "ms/token", "heldout_correction_scoped", cpu,
            "absolute held-out correction prediction error", 2.0,
            scope=("Only the exclusive epilogue+head correction at widths 960 and 1152; not a universal CPU curve, "
                   "CPU-busy metric, ten-stage sum, or base Tick CPU timing."),
        ),
        summarize(
            "e2e_token", "ms/token", "heldout_paired_delta_scoped", e2e,
            "paired variant-delta error", 1.0,
            scope=("Held-out A schedule delta, B schedule delta, C P2G-vs-P1G, and C P3p-vs-P1G only. "
                   "This does not calibrate absolute e2e token latency."),
            excluded_physical_context=(
                "The 433.4 ms/token L110 figure is from an older simulator path with no matching current Tick prediction; "
                "it is not an error anchor."
            ),
        ),
    ]
    # Required output order, independent of construction details.
    order = {name: i for i, name in enumerate((
        "rsp_gemv_i4", "sp_dma", "pi_stream", "cpu_tail_sample", "engram_read", "e2e_token"
    ))}
    rows.sort(key=lambda row: order[row["family"]])
    source_manifest = [
        {"name": name, "path": str(path), "sha256": sha256(path)}
        for name, path in INPUTS.items()
    ]
    card = {
        "schema_version": "accuracy_card_v1",
        "error_convention": "SIM minus PHYS. Delta rows compare like-for-like variant effects; CPU row compares the reported held-out residual-correction prediction with PHYS.",
        "minimum_resolvable_delta_rule": (
            "For paired-delta errors, use max_abs_error. For absolute per-variant prediction errors, use 2 * max_abs_error as a conservative difference between two variants. "
            "No threshold is defined for uncalibrated families."
        ),
        "families": rows,
        "source_manifest": source_manifest,
    }
    OUT.write_text(json.dumps(card, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
