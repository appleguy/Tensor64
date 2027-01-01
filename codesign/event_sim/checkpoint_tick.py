"""Opt-in Tick lowering for pinned Falcon-H1 and Monad checkpoint geometry.

The simulator is deliberately explicit about evidence: physical counters
calibrate unit times, D640 telemetry calibrates the current PI path, and each
new-shape result is SIM-TICK. This does not modify frozen Tick predictors.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from codesign import pwd0
from .resource_dag import Task, schedule_tasks

ROOT = Path(__file__).resolve().parent
GEOMETRY_PATH = ROOT / "checkpoint_geometries.json"
TICKS_PER_SECOND = 46_875_000
TICKS_PER_MS = TICKS_PER_SECOND / 1000
RECORDED_PI_TICKS_PER_BYTE = 2.4078  # the D640 recordings below ran at PWD4
CURRENT_PI_TICKS_PER_BYTE = RECORDED_PI_TICKS_PER_BYTE if pwd0.replaying("pwd4") else pwd0.ticks_per_byte()
CURRENT_PI_BYTES_PER_SECOND = TICKS_PER_SECOND / CURRENT_PI_TICKS_PER_BYTE
BASE_CONTEXT_N1 = 15
BASE_CONTEXT_N20 = 34

# Source rows are physical N64 telemetry from the Falcon-H1 stage-8 capture.
# FINE_MAMBA and FINE_ATTN are both nested within SMOL_STEP.attn_ticks.
# SMOL_STEP.dma_ticks is foreground wait, not total PI service.
FALCON_PHYSICAL = {
    "source": "MEASURED-PHYS benchmarks/n64/hardware_telemetry.c; physical-sc64/20261005-143948--0700-falcon-h1-24tok-bitexact-stage8/telemetry.txt",
    "ticks_per_second": TICKS_PER_SECOND,
    "rom_bytes": 51_243_040,
    "n1": {
        "step": 216_228_265,
        "dma": 107_078_397,
        "head": 39_463_100,
        "mamba": {"prep": 9_722_429, "scan": 2_352_469, "gate": 3_510_965},
        "attention": {"rope": 257_028, "dots": 1_954_240, "softmax": 405_968, "reduce": 2_319_980},
        "mamba_attention_stage": 20_695_499,
        "pi_raw": 201_380_479,
        "pi_bytes_completed": 51_240_960,
    },
    "n20": {
        "step": 216_253_031,
        "dma": 99_931_925,
        "head": 39_463_529,
        "mamba": {"prep": 9_690_725, "scan": 2_358_364, "gate": 3_521_987},
        "attention": {"rope": 258_178, "dots": 4_466_552, "softmax": 880_341, "reduce": 5_199_238},
        "mamba_attention_stage": 26_547_984,
        "pi_raw": 201_394_935,
        "pi_bytes_completed": 51_240_960,
    },
}

CALIBRATION = {
    "pi_source": "MEASURED-PHYS b-ecz.3; physical PI 2.4078 ticks/B at 46.875 MHz; run_fast_round_poll_out + run_resident_lba8500000",
    "residency_source": "MEASURED-PHYS b-ecz.3; ROM f2a408f2 1118.62 ms vs residency build 1072.22 ms; PI bytes 14,757,760 -> 13,829,760",
    "residency_delta_ms": 46.4,
    "residency_delta_bytes": 928_000,
    "residency_pi_floor_ms": 928_000 * RECORDED_PI_TICKS_PER_BYTE / TICKS_PER_MS,
    "d640_raw_pi_bytes": 14_757_760,
    "d640_raw_pi_floor_ms": 14_757_760 * RECORDED_PI_TICKS_PER_BYTE / TICKS_PER_MS,
    "pi_bytes_per_second": CURRENT_PI_BYTES_PER_SECOND,
    "d640_rom_ms": 1118.62,
    "d640_resident_ms": 1072.22,
    "falcon": FALCON_PHYSICAL,
}


@dataclass(frozen=True)
class Geometry:
    raw: dict[str, Any]

    @property
    def name(self) -> str:
        return str(self.raw["model_id"])

    def __getattr__(self, key: str) -> Any:
        try:
            return self.raw[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    @property
    def layer_ops(self) -> tuple[tuple[str, ...], ...]:
        ops: list[tuple[str, ...]] = []
        for run in self.raw["layer_type_runs"]:
            ops.extend([tuple(run["ops"])] * run["count"])
        return tuple(ops)

    @property
    def state_elements_per_layer(self) -> int:
        return self.mamba_n_heads * self.mamba_d_head * self.mamba_d_state

    @property
    def kv_bytes_per_context_position(self) -> int:
        return (self.num_hidden_layers * 2 * self.num_key_value_heads *
                self.head_dim * 2)


def load_geometries(path: Path = GEOMETRY_PATH) -> dict[str, Geometry]:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read geometry input {path}: {exc}") from exc
    if doc.get("schema") != "Tensor64 Tick pinned checkpoint geometry v1":
        raise ValueError("unsupported checkpoint geometry schema")
    result: dict[str, Geometry] = {}
    for row in doc.get("models", []):
        geometry = Geometry(row)
        required = ("hidden_size", "intermediate_size", "num_hidden_layers",
                    "vocab_size", "num_attention_heads", "num_key_value_heads",
                    "head_dim", "num_parameters")
        if any(type(getattr(geometry, field)) is not int or getattr(geometry, field) <= 0
               for field in required):
            raise ValueError(f"invalid positive integer geometry for {geometry.name}")
        if len(geometry.layer_ops) != geometry.num_hidden_layers:
            raise ValueError(f"layer type runs do not cover {geometry.name}")
        for ops in geometry.layer_ops:
            if "attention" not in ops or "MLP" not in ops:
                raise ValueError(f"attention and MLP required in every layer: {geometry.name}")
            if geometry.model_type == "falcon_h1" and "Mamba2" not in ops:
                raise ValueError(f"Falcon-H1 layer missing Mamba2: {geometry.name}")
        result[geometry.name] = geometry
    if len(result) != 2:
        raise ValueError("geometry input must contain Monad and Falcon-H1")
    return result


def _sum(values: dict[str, int]) -> int:
    return sum(values.values())


def _ticks_to_ms(ticks: float) -> float:
    return ticks / TICKS_PER_MS


def _linear_at_n1_n20(values: dict[str, int], unit: str, context: int) -> float:
    y1, y20 = values["n1"][unit], values["n20"][unit]
    return max(0.0, y1 + (context - BASE_CONTEXT_N1) *
               (y20 - y1) / (BASE_CONTEXT_N20 - BASE_CONTEXT_N1))


def _attn_parts(geometry: Geometry, context: int) -> dict[str, float]:
    physical = FALCON_PHYSICAL
    query_ratio = (geometry.num_hidden_layers * geometry.num_attention_heads /
                   (24 * 8))
    falcon_kv_per_position = 24 * 2 * 2 * 64 * 2
    kv_ratio = geometry.kv_bytes_per_context_position / falcon_kv_per_position
    result = {
        unit: _linear_at_n1_n20(
            {"n1": physical["n1"]["attention"], "n20": physical["n20"]["attention"]},
            unit, context) * (kv_ratio if unit == "reduce" else query_ratio)
        for unit in ("rope", "dots", "softmax", "reduce")
    }
    fine20 = _sum(physical["n20"]["attention"])
    remainder = (physical["n20"]["mamba_attention_stage"] -
                 _sum(physical["n20"]["mamba"]) - fine20)
    if remainder < 0:
        raise ValueError("Falcon fine Mamba and attention exceed their enclosing stage")
    result["attention_other"] = remainder * query_ratio
    return result


def _int4_floor_bytes(parameters: int) -> int:
    """INT4 plus one scale byte per 256 weights; geometry-only FLOOR."""
    return (parameters + 1) // 2 + (parameters + 255) // 256


def _weight_bytes(geometry: Geometry) -> tuple[int, str]:
    if geometry.model_type == "falcon_h1":
        return FALCON_PHYSICAL["rom_bytes"], FALCON_PHYSICAL["source"]
    return _int4_floor_bytes(geometry.num_parameters), "FLOOR: INT4 + one scale byte/256 parameters"


def _event(name: str, ticks: float, detail: str,
           evidence_label: str = "SIM-TICK", *, unit: str) -> dict[str, Any]:
    whole_ticks = max(0, round(ticks))
    return {"name": name, "ticks": whole_ticks, "ms": _ticks_to_ms(whole_ticks),
            "detail": detail, "evidence_label": evidence_label, "unit": unit}


def predict(geometry: Geometry, context: int,
            weight_format: str | None = None) -> dict[str, Any]:
    """weight_format=None keeps the INT4 floor / Falcon ROM output; a quant_decode_cost
    format name prices that format's bytes/token (FLOOR) plus RSP decode cycles."""
    if type(context) is not int or context <= 0:
        raise ValueError("context must be positive")
    fmt = None
    if weight_format is not None:
        from . import quant_decode_cost as qdc
        if weight_format not in qdc.FORMATS:
            raise ValueError(f"unknown weight format {weight_format}")
        fmt = qdc.FORMATS[weight_format]
        if fmt["cycles"] is None:
            raise ValueError(f"{weight_format} has no RSP decode price ({fmt['cycles_label']})")
    physical = FALCON_PHYSICAL["n20"]
    base_mamba = physical["mamba"]
    base_mamba_attention = physical["mamba_attention_stage"]
    base_head = physical["head"]
    base_non_pi = physical["step"] - physical["dma"]
    # The full elapsed head counter is an upper proxy for non-PI head
    # time; we cannot separate its share of foreground PI wait here.
    residual = base_non_pi - base_mamba_attention - base_head
    if residual <= 0:
        raise ValueError("physical Falcon decomposition has nonpositive residual")

    mlp_ratio = (geometry.num_hidden_layers * geometry.hidden_size * geometry.intermediate_size /
                 (24 * 512 * 768))
    head_ratio = geometry.vocab_size * geometry.hidden_size / (32768 * 512)
    attention = _attn_parts(geometry, context)
    weight_bytes, weight_source = _weight_bytes(geometry)
    if fmt is not None:
        weight_bytes = qdc.weight_bytes(geometry, weight_format)
        weight_source = f"FLOOR: {weight_format} ({fmt['note']}) from per-matrix geometry shapes"
    pi_ticks = weight_bytes / CURRENT_PI_BYTES_PER_SECOND * TICKS_PER_SECOND
    events = [_event("weight_PI", pi_ticks,
                     f"{weight_bytes:,} B; {pwd0.source('pwd4')}", "FLOOR", unit="PI")]
    if fmt is not None:
        macs = qdc.matrix_params(geometry)
        decode_ticks = macs * fmt["cycles"] / (qdc.RSP_MHZ * 1e6) * TICKS_PER_SECOND
        events.append(_event(f"weight_decode_{weight_format}", decode_ticks,
                             f"{macs:,} MACs x {fmt['cycles']:.4f} RSP cycles/MAC [{fmt['cycles_label']}] at {qdc.RSP_MHZ} MHz; serialized after PI; format overlay does not remove legacy work from the other counters", unit="RSP"))

    if geometry.model_type == "falcon_h1":
        # Exact pinned Falcon-H1 state geometry matches the physically profiled
        # 24-layer model. The counters are aggregate physical sub-units.
        for name, ticks in base_mamba.items():
            events.append(_event(f"Mamba2_{name}", ticks,
                                 f"MEASURED-PHYS aggregate/{geometry.num_hidden_layers} layers",
                                 "SIM-TICK", unit="mixed CPU/RSP/SP DMA" if name == "scan" else "CPU"))
    for name in ("rope", "dots", "softmax", "reduce", "attention_other"):
        event_name = "attention_other" if name == "attention_other" else f"attention_{name}"
        events.append(_event(event_name, attention[name],
                             "SIM-TICK from physical Falcon fine-attention slope; KV reduce scales by KV bytes", unit="CPU"))

    residual_ticks = residual * mlp_ratio
    events.append(_event("MLP_norm_other", residual_ticks,
                         "SIM-TICK shape-scaled Falcon non-Mamba/non-attention residual", unit="mixed/unseparated"))
    head_ticks = base_head * head_ratio
    events.append(_event("vocab_head", head_ticks,
                         "SIM-TICK vocab*hidden scaling of Falcon head elapsed time; includes an unknown PI-wait share in the source",
                         unit="mixed/unseparated"))

    tasks: list[Task] = []
    previous: str | None = None
    for item in events:
        deps = (previous,) if previous else ()
        tasks.append(Task(item["name"], item["ticks"], (item["unit"],), deps))
        previous = item["name"]
    schedule = schedule_tasks(tasks, {item["unit"]: 1 for item in events})
    starts = {span.name: span for span in schedule.spans}
    for item in events:
        span = starts[item["name"]]
        item["start_ms"] = _ticks_to_ms(span.start)
        item["end_ms"] = _ticks_to_ms(span.end)

    by_unit = {unit: [item["name"] for item in events if item["unit"] == unit]
               for unit in ("CPU", "RSP", "PI", "SP DMA", "mixed CPU/RSP/SP DMA", "mixed/unseparated")}
    kv_bytes = context * geometry.kv_bytes_per_context_position
    state_elements = (geometry.num_hidden_layers * geometry.state_elements_per_layer
                      if geometry.model_type == "falcon_h1" else 0)
    return {
        "label": "SIM-TICK",
        "model_id": geometry.name,
        "revision": geometry.revision,
        "context": context,
        "layers": len(geometry.layer_ops),
        "layer_ops": list(geometry.layer_ops[0]),
        "weights": {"bytes": weight_bytes, "source_label": "FLOOR" if fmt is not None else "MEASURED-PHYS" if geometry.model_type == "falcon_h1" else "FLOOR", "source": weight_source,
                    **({"format": weight_format, "rsp_cycles_per_mac": fmt["cycles"], "rsp_cycles_label": fmt["cycles_label"]} if fmt is not None else {})},
        "kv": {"bytes_bf16": kv_bytes, "bytes_per_context_position": geometry.kv_bytes_per_context_position, "precision_bytes": 2, "label": "SIM-TICK geometry; KV bandwidth priced in attention reduce event"},
        "mamba_state": {"elements": state_elements, "bytes_int16": state_elements * 2, "label": "SIM-TICK geometry; Falcon-H1 only"},
        "events": events,
        "timeline": {"events": len(events), "makespan_ticks": schedule.makespan_ticks, "makespan_ms": _ticks_to_ms(schedule.makespan_ticks), "serialization": "single dependent token path; no DMA/compute overlap assumed",
                     "events_by_unit": by_unit,
                     "attribution_note": "Empty unit means no standalone price, not zero work. Mixed spans are elapsed, not constituent-unit occupancy."},
        "optimization_savings": optimization_savings(geometry, context, attention, head_ticks, weight_bytes),
        "limitations": [
            "MLP_norm_other is an aggregate physical Falcon residual scaled by layers*hidden*intermediate; not a direct isolated MLP counter.",
            "Monad Llama kernels and BF16 KV traffic are extrapolated. Existing window-32 FP32 Monad hardware logs are not a matched INT4/full-context validation.",
            "Input embedding lookup and tokenizer cost are not priced; vocab_head is output projection/head only.",
            "Head elapsed includes an unknown share of PI wait. Using it as a non-PI head proxy also shifts the residual; don't interpret either as an isolated service time.",
            "Single-path serialization is a scenario, not a physical bound or an overlap measurement.",
            "The optional format overlay adds modeled RSP work to legacy aggregate counters that may already include GEMV work; it is not a replacement-kernel prediction."
        ],
    }


def optimization_savings(geometry: Geometry, context: int,
                         attention: dict[str, float], head_ticks: float,
                         weight_bytes: int) -> list[dict[str, Any]]:
    resident_bytes = min(6_000_000, weight_bytes)
    resident_ms = resident_bytes / CURRENT_PI_BYTES_PER_SECOND * 1000
    shortlist_fraction = min(2048, geometry.vocab_size) / geometry.vocab_size
    vocab_ms = _ticks_to_ms(head_ticks) * (1 - shortlist_fraction)
    kv_ms = _ticks_to_ms(attention["reduce"]) * 0.5
    options = [
        {"name": "6 MB weight residency", "saved_ms": resident_ms, "label": "FLOOR", "risk": "requires 6 MB budget after runtime buffers"},
        {"name": "2K vocabulary shortlist", "saved_ms": vocab_ms, "label": "SIM-TICK", "risk": "output-changing; compute-only saving, no PI bytes credited"},
        {"name": "INT8 KV cache", "saved_ms": kv_ms, "label": "SIM-TICK", "risk": "assumes attention reduce time is KV-byte-linear; accuracy unmeasured"},
        {"name": "attention/MLP fusion", "saved_ms": 0.0, "label": "SIM-TICK", "risk": "no physical fused event or transferable cost; zero credited"},
    ]
    return sorted(options, key=lambda row: (-row["saved_ms"], row["name"]))


def heldout_falcon() -> dict[str, Any]:
    measured = FALCON_PHYSICAL["n1"]
    compute_ticks = measured["step"] - measured["dma"]
    pi_bytes = 49_800_000
    pi_rate = pwd0.REPLAY["falcon-oct"]["rate_MBps"] * 1e6  # replays that recorded run
    pi_floor_ms = pi_bytes / pi_rate * 1000
    prediction_ms = pi_floor_ms + _ticks_to_ms(compute_ticks)
    reference_ms = 10_000.0
    return {
        "label": "SIM-TICK",
        "reference_kind": "ARES_HISTORICAL_APPROX",
        "heldout_context_approx": 2,
        "non_pi_unit_source_context": BASE_CONTEXT_N1,
        "pi_floor_ms": pi_floor_ms,
        "physical_non_pi_ms": _ticks_to_ms(compute_ticks),
        "prediction_ms": prediction_ms,
        "reference_ms_approx": reference_ms,
        "absolute_error_ms": prediction_ms - reference_ms,
        "relative_error_percent": (prediction_ms - reference_ms) / reference_ms * 100,
        "floor_only_error_percent": (pi_floor_ms - reference_ms) / reference_ms * 100,
        "fit_policy": "historical Ares summary not used in calibration; only its stated PI bytes/rate are input; approximate cross-stack comparison, not a physical held-out check",
        "source": "docs/HANDOFF_FALCON_RSP_SCAN_2026-10-03.md (Ares guest, default PI)",
    }


def falcon_stage8_pi_overlap() -> dict[str, Any]:
    """Counter comparison on the retained physical INT4 cartridge build.

    The difference illustrates hidden service, not a measured event timeline:
    the two counters have different definitions and may have edge effects.
    """
    rows = {}
    for name in ("n1", "n20"):
        physical = FALCON_PHYSICAL[name]
        step, wait, service = (physical[key] for key in ("step", "dma", "pi_raw"))
        serialized = service + step - wait
        rows[name] = {
            "step_ms": _ticks_to_ms(step),
            "pi_wait_ms": _ticks_to_ms(wait),
            "pi_service_ms": _ticks_to_ms(service),
            "pi_completed_bytes": physical["pi_bytes_completed"],
            "serialized_ms": _ticks_to_ms(serialized),
            "serialization_excess_pct": (serialized - step) / step * 100,
        }
    return {
        "kind": "SAME_CAPTURE_DIAGNOSTIC",
        "source": FALCON_PHYSICAL["source"],
        "telemetry_sha256": "fa13ddea1c2557fd0a247c4d7685b8baff7bda80e4b070ff7559f263fb93d802",
        "note": "Uses the same physical step in each estimate; not held-out validation or a W8/SD result.",
        "rows": rows,
    }


def calibration_unit_costs() -> dict[str, Any]:
    n1, n20 = FALCON_PHYSICAL["n1"], FALCON_PHYSICAL["n20"]
    layers = 24
    state_elements = 24 * 32 * 64
    return {
        "mamba_ms_per_layer": {
            name: _ticks_to_ms(ticks) / layers
            for name, ticks in n20["mamba"].items()
        },
        "mamba_scan_ticks_per_state_element": n20["mamba"]["scan"] / (layers * state_elements),
        "attention_ms_per_context_all_layers": {
            name: _ticks_to_ms((n20["attention"][name] - n1["attention"][name]) /
                               (BASE_CONTEXT_N20 - BASE_CONTEXT_N1))
            for name in ("rope", "dots", "softmax", "reduce")
        },
        "falcon_non_attention_residual_ms_per_layer": _ticks_to_ms(
            n20["step"] - n20["dma"] - n20["mamba_attention_stage"] - n20["head"]
        ) / layers,
    }


def render_markdown(geometries: dict[str, Geometry], weight_format: str | None = None) -> str:
    falcon = geometries["tiiuae/Falcon-H1-Tiny-90M-Instruct"]
    monad = geometries["PleIAs/Monad"]
    predictions = [predict(model, ctx, weight_format) for model in (falcon, monad) for ctx in (64, 256)]
    heldout = heldout_falcon()
    lines = [
        "# Tick pinned-checkpoint predictions",
        "",
        *([f"Weight format: {weight_format} (bytes FLOOR, decode cycles per quant_decode_cost.FORMATS)."] + [""] if weight_format else []),
        "Evidence labels are kept separate: MEASURED-PHYS calibrates constants, FLOOR is a transfer lower bound, and SIM-TICK is an extrapolated event schedule.",
        "",
        "## MEASURED-PHYS calibration",
        f"- Cartridge bus: {pwd0.source('pwd4')}; rate {CURRENT_PI_BYTES_PER_SECOND / 1_000_000:.6f} MB/s.",
        f"- D640 residency: {CALIBRATION['residency_source']}; delta {CALIBRATION['residency_delta_bytes']:,} B / {CALIBRATION['residency_delta_ms']:.2f} ms; per-byte FLOOR {CALIBRATION['residency_pi_floor_ms']:.1f} ms.",
        f"- D640 raw PI FLOOR: {CALIBRATION['d640_raw_pi_bytes']:,} B = {CALIBRATION['d640_raw_pi_floor_ms']:.1f} ms at the physical ticks/B rate.",
        f"- Falcon unit counters: {FALCON_PHYSICAL['source']}; 46.875 MHz; Falcon ROM {FALCON_PHYSICAL['rom_bytes']:,} B/token.",
        "- Physical unit prices: Mamba2 prep/scan/gate " + "/".join(f"{value:.2f}" for value in calibration_unit_costs()["mamba_ms_per_layer"].values()) + " ms/layer; scan " + f"{calibration_unit_costs()['mamba_scan_ticks_per_state_element']:.3f} ticks/state-element.",
        "- Physical attention slopes (all 24 Falcon layers): " + ", ".join(f"{key}={value:.3f} ms/context" for key, value in calibration_unit_costs()["attention_ms_per_context_all_layers"].items()) + "; residual other=" + f"{calibration_unit_costs()['falcon_non_attention_residual_ms_per_layer']:.2f} ms/layer.",
        "",
        "## SIM-TICK predictions",
        "| Model | Context | PI floor ms | Mamba ms | Attention ms | MLP/norm/other ms | Vocab/head ms | Serialized total ms | KV cache B |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for pred in predictions:
        durations = {row["name"]: row["ms"] for row in pred["events"]}
        pi = durations["weight_PI"]
        mamba = sum(value for name, value in durations.items() if name.startswith("Mamba2_"))
        attn = sum(value for name, value in durations.items() if name.startswith("attention_"))
        lines.append(f"| {pred['model_id']} | {pred['context']} | {pi:.1f} | {mamba:.1f} | {attn:.1f} | {durations['MLP_norm_other']:.1f} | {durations['vocab_head']:.1f} | {pred['timeline']['makespan_ms']:.1f} | {pred['kv']['bytes_bf16']:,} |")
    for pred in predictions:
        lines.extend(["", f"### {pred['model_id']} context {pred['context']} per-unit timeline"])
        for item in pred["events"]:
            lines.append(f"- {item['unit']} / {item['name']} [{item['evidence_label']}]: {item['start_ms']:.1f}–{item['end_ms']:.1f} ms ({item['ms']:.1f} ms); {item['detail']}.")
        lines.append("- Ranked optimizations (saved ms): " + "; ".join(
            f"{i + 1}. {row['name']} {row['saved_ms']:.1f} ({row['label']}; {row['risk']})"
            for i, row in enumerate(pred["optimization_savings"])))
    lines.extend([
        "",
        "## Physical stage-8 PI overlap diagnostic (same capture)",
        "- PI foreground wait is not PI service. Replacing wait with raw completed-transfer service and serializing the same row's remaining time gives:",
        "",
        "| Stage-8 row | Measured step ms | PI wait ms | PI raw service ms | Same-row serialized ms | Excess |",
        "|---|---:|---:|---:|---:|---:|",
        *[f"| {name} | {row['step_ms']:.1f} | {row['pi_wait_ms']:.1f} | {row['pi_service_ms']:.1f} | {row['serialized_ms']:.1f} | +{row['serialization_excess_pct']:.2f}% |"
          for name, row in falcon_stage8_pi_overlap()["rows"].items()],
        "",
        "- This is counter arithmetic, not measured overlap intervals, held-out validation, or W8/SD timing.",
        "",
        "## Historical Ares comparison (not physical validation)",
        f"- PI-only floor: {heldout['pi_floor_ms'] / 1000:.3f} s vs ~10.000 s reference; error {heldout['floor_only_error_percent']:+.2f}%.",
        "",
        f"- Full serialized Tick estimate: {heldout['prediction_ms'] / 1000:.3f} s vs ~10.000 s reference; error {heldout['relative_error_percent']:+.2f}% ({heldout['absolute_error_ms']:+.0f} ms).",
        f"- Non-PI unit baseline: {heldout['physical_non_pi_ms']:.1f} ms from Falcon n=1 physical context {heldout['non_pi_unit_source_context']}; old held-out context is ~{heldout['heldout_context_approx']} and was not used for a correction. Source: {heldout['source']}.",
        "",
        "## SIM-TICK limits",
        "- Source Falcon attn_ticks encloses both fine Mamba and fine attention; subtract both exactly once when forming attention_other.",
        "- MLP/norm/other is an aggregate Falcon residual scaled by layers×hidden×intermediate. The head counter is elapsed time, with an unknown share of PI wait, not an isolated head service measurement.",
        "- RSP and SP DMA mixed spans do not provide standalone engine occupancy. Optional format overlays can include work already in the legacy counters; use separate kernel prices for replacement experiments.",
        "- Monad Llama attention, BF16 KV, INT4 weights and unit-cost transfer are extrapolations; the [window-32 FP32 physical audit](MONAD_WINDOW32_CAPTURE.md) measures body only and is not a matched INT4 validation.",
        "- Input embedding lookup is not priced. KV cache bytes are explicit; KV read time is priced through the Falcon reduce-counter slope.",
        "- Residency assumes 6,000,000 streamed weight bytes remain resident; output shortlist is model-changing; fusion receives 0 ms without a physical fused measurement.",
        "- Context slope is fit only to Falcon positions 15 and 34 and extrapolated to 64/256.",
        "",
    ])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, default=GEOMETRY_PATH)
    parser.add_argument("--markdown", action="store_true")
    parser.add_argument("--format", dest="weight_format", default=None,
                        help="quant_decode_cost format name (default: INT4 floor / Falcon ROM)")
    args = parser.parse_args(argv)
    geometries = load_geometries(args.geometry)
    if args.markdown:
        print(render_markdown(geometries, args.weight_format), end="")
    else:
        print(json.dumps({"calibration": CALIBRATION,
                          "heldout": heldout_falcon(),
                          "physical_stage8_overlap": falcon_stage8_pi_overlap(),
                          "predictions": [predict(model, ctx, args.weight_format)
                                          for model in geometries.values()
                                          for ctx in (64, 256)]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
