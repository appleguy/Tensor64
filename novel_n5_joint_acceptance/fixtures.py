#!/usr/bin/env python3
"""Deterministic public synthetic fixtures, generated locally without a corpus."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from joint_trace import (SCHEMA, Geometry, MODES, POLICIES, acceptance, analyze,
                         build_graph, digest, reference_row)

RESIDUALS = [
    "Public synthetic token/route fixtures; no trained student acceptance or quality measurement.",
    "Byte geometry, residency, request sizes and all live-buffer sizes are assumptions.",
    "Scalar causal-prefix surrogate is not the Arch A attention/loop/Engram numerical graph.",
    "No measured PI/SD/SP service durations, overlap, RSP implementation, physical deadline or speed evidence.",
    "Cold transaction caches; one-request Engram staging; no cross-transaction cache retention.",
    "Drafter work, prefill, SP-DMA and internal RDRAM traffic are excluded and cannot be inferred zero.",
    "Source student receipt: exact opaque-ID/file-hash checks only; no semantic or near-duplicate checks.",
    "Source student receipt: rights and independent acceptance not established by its checker.",
    "Source student receipt: legacy General-root 178 train and 4 validation hits remain unmapped.",
    "Source student receipt: 297 train and 2 Q16 selection lexical candidates excluded but not independently dispositioned.",
    "Source student receipt: no semantic/source-family or SFT all-turn scan; validation arrays byte-identical across named domains.",
]
CASES = {
    "high_accept_low_reuse": ("unique", "all"),
    "low_accept_high_reuse": ("reuse", "none"),
    "high_accept_high_reuse": ("reuse", "all"),
    "alternating_cache_thrash": ("alternating", "all"),
    "mixed_prefixes": ("alternating", "mixed"),
    "no_draft": ("reuse", "empty"),
}


def make_trace(name, width, mode="prev_token_early", total_outputs=33, geometry=None):
    g = geometry or Geometry()
    pattern, acceptance_pattern = CASES[name]
    history = [13, 29, 7]  # Public invented integer prompt. No tokenizer text.
    initial = list(history)
    steps, outputs = [], []
    while len(outputs) < total_outputs:
        step_number = len(steps)
        # This is controlled fixture construction, not a realistic drafter.
        oracle_history = list(history)
        proposals = []
        for _ in range(width):
            _, token = reference_row(oracle_history, g, pattern)
            proposals.append(token); oracle_history.append(token)
        if acceptance_pattern == "none":
            proposals[0] = (proposals[0] % 251) + 1
        elif acceptance_pattern == "mixed":
            accepted = step_number % (width + 1)
            if accepted < width:
                proposals[accepted] = (proposals[accepted] % 251) + 1
        elif acceptance_pattern == "empty":
            proposals = []
        inputs = [history[-1]] + proposals
        events = build_graph(history[:-1], inputs, g, pattern, mode)
        # Direct scalar oracle evaluates the entire speculative branch.
        branch = list(history[:-1])
        predictions = []
        for token in inputs:
            branch.append(token)
            _, prediction = reference_row(branch, g, pattern)
            predictions.append(prediction)
        commit = acceptance(proposals, predictions, total_outputs - len(outputs))
        serial_history = list(history)
        serial_emitted, serial_states, serial_graphs = [], [], []
        for _ in commit["emitted_tokens"]:
            value, token = reference_row(serial_history, g, pattern)
            serial_states.append(value); serial_emitted.append(token)
            serial_graphs.append(build_graph(serial_history[:-1], [serial_history[-1]], g, pattern, mode))
            serial_history.append(token)
        assert serial_emitted == commit["emitted_tokens"]
        steps.append(dict(id=f"{name}:{width}:{step_number}", history_digest=digest(history),
                          proposals=proposals, inputs=inputs,
                          output_limit=total_outputs - len(outputs), eos_token=None,
                          commit=commit, events=events, serial_graphs=serial_graphs,
                          serial_emitted_tokens=serial_emitted, serial_state_signatures=serial_states,
                          serial_after_history_digest=digest(serial_history)))
        history = serial_history
        outputs.extend(serial_emitted)
    return dict(schema=SCHEMA, evidence="HOST", accounting_evidence="SIM", data_status="UNCLEAN",
                role="public_synthetic", fixture=name, route_mode=mode, width=width,
                residuals=RESIDUALS, geometry=asdict(g), steps=steps,
                initial_prompt=initial, expected_output_digest=digest(outputs),
                pins=dict(model="synthetic_scalar_v1", tokenizer="invented_integer_alphabet_1_to_251",
                          training_checkpoint=None, corpus=None))


def run_suite(out, source_geometry=False):
    out.mkdir(parents=True, exist_ok=True)
    (out / "traces").mkdir(exist_ok=True)
    (out / "schedules").mkdir(exist_ok=True)
    rows = []
    g = (Geometry(layers=10, experts=10, expert_bytes=495360,
                  shared_bytes_per_layer=875136, head_bytes=1089792,
                  input_row_bytes=272, engram_requests_per_row=8,
                  activation_bytes=1024, state_bytes_per_row=256)
         if source_geometry else Geometry())
    for name in CASES:
        for width in (1, 2, 4, 8):
            trace = make_trace(name, width, geometry=g)
            trace["geometry_source"] = ("multi_position_v1.py plan-6d payload; synthetic graph; not Arch A loops" if source_geometry else "small synthetic")
            key = f"{name}_m{width}"
            (out / "traces" / f"{key}.json").write_text(json.dumps(trace, separators=(",", ":")) + "\n")
            for policy in POLICIES:
                result = analyze(trace, policy)
                assert result["output_digest"] == trace["expected_output_digest"]
                (out / "schedules" / f"{key}_{policy.name}.json").write_text(json.dumps(result, separators=(",", ":")) + "\n")
                rows.append({k: v for k, v in result.items() if k != "steps"})
    # Same acceptance and route identity with distinct causal availability.
    modes = []
    for mode in MODES:
        trace = make_trace("high_accept_high_reuse", 8, mode, geometry=g)
        for policy in POLICIES:
            result = analyze(trace, policy)
            (out / "schedules" / f"route_mode_{mode}_{policy.name}.json").write_text(json.dumps(result, separators=(",", ":")) + "\n")
            modes.append({k: v for k, v in result.items() if k != "steps"})
    (out / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    (out / "route_modes.json").write_text(json.dumps(modes, indent=2) + "\n")
    lines = ["# HOST fixture execution / SIM byte accounting — UNCLEAN", "",
             "Each row is 33 committed synthetic outputs. M is maximum proposal slots; Q = K+1 verifier input rows.",
             "Serial baseline executes one cold-cache target row per committed output; no drafter or prefill work is priced.", "",
             "| Fixture | M | Policy | Verify steps | Rows | Accepted / proposed | Bytes | Bytes/output | Serial bytes/output | Ratio | Peak live B | Reloads | Verdict |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        c = r["counts"]
        lines.append(f"| {r['fixture']} | {r['width']} | {r['policy']['name']} | {c['verify_steps']} | {c['verifier_rows']} | {c['accepted_tokens']}/{c['proposal_slots']} | {c['total_bytes']} | {r['bytes_per_committed_output']:.3f} | {r['serial_bytes_per_committed_output']:.3f} | {r['traffic_ratio_to_serial']:.6f} | {r['live_peak_bytes']['total']} | {c['expert_reloads']} | {r['byte_policy_verdict']} |")
    (out / "tables.md").write_text("\n".join(lines) + "\n")
    components = ["total", "activations", "expert_staging", "shared_staging", "transaction_state", "metadata", "engram_staging"]
    live_lines = ["# SIM live buffer maxima — UNCLEAN", "",
                  "Maximum across the six fixtures; component maxima may occur at different events. Do not sum them. Includes synthetic 8,192 B base; not a whole-model RDRAM map.", "",
                  "| M | Policy | " + " | ".join(components) + " |",
                  "|---:|---|" + "---:|" * len(components)]
    for width in (1, 2, 4, 8):
        for policy in POLICIES:
            subset = [r for r in rows if r["width"] == width and r["policy"]["name"] == policy.name]
            maxima = [max(r["live_peak_bytes"][key] for r in subset) for key in components]
            live_lines.append(f"| {width} | {policy.name} | " + " | ".join(map(str, maxima)) + " |")
    (out / "live_buffers.md").write_text("\n".join(live_lines) + "\n")
    print(json.dumps(dict(evidence="HOST", accounting_evidence="SIM", data_status="UNCLEAN",
                          main_rows=len(rows), route_mode_rows=len(modes), fixtures=len(CASES),
                          widths=[1, 2, 4, 8], committed_outputs_per_run=33,
                          verdicts=dict(__import__('collections').Counter(r["byte_policy_verdict"] for r in rows)))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--source-geometry", action="store_true")
    args = p.parse_args()
    run_suite(args.out, args.source_geometry)
