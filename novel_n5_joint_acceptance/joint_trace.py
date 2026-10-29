#!/usr/bin/env python3
"""HOST trace adapter and SIM payload scheduler. No ML/GPU/network dependency.

Schema and limitations: README.md. Synthetic arithmetic is an instrumentation
oracle, never a Tensor64 model. Logical event ordinals are not clock ticks.
"""
from __future__ import annotations

import argparse
from collections import Counter, OrderedDict
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

SCHEMA = "n5-joint-trace-v1"
MOD = 2147483647
TRAFFIC = ("pi_shared", "pi_head", "pi_expert", "pi_input", "sd_engram")
MODES = ("current", "early_layer", "prev_token", "prev_token_early")


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class Geometry:
    # Deliberately small synthetic geometry; every byte field is an assumption.
    layers: int = 3
    experts: int = 32
    expert_bytes: int = 4096
    shared_bytes_per_layer: int = 1024
    head_bytes: int = 512
    input_row_bytes: int = 32
    engram_requests_per_row: int = 2
    engram_request_bytes: int = 512
    activation_bytes: int = 128
    row_metadata_bytes: int = 64
    state_bytes_per_row: int = 64
    resident_base_bytes: int = 8192

    def __post_init__(self):
        for name, value in asdict(self).items():
            require(type(value) is int and value >= 0, f"invalid geometry {name}")
        require(self.layers > 0 and self.experts > 0 and self.expert_bytes > 0,
                "layers, experts and bank bytes must be positive")


@dataclass(frozen=True)
class Policy:
    name: str
    regroup: bool
    row_window: int | None
    expert_slots: int | None
    shared_slots: int | None
    live_limit_bytes: int | None = None


POLICIES = (
    Policy("no_regroup", False, None, 0, None),
    Policy("ideal_regroup", True, None, None, None),
    Policy("finite_w2_c1", True, 2, 1, 1),
    Policy("finite_w4_c2", True, 4, 2, 1),
)
SERIAL = Policy("serial", False, 1, 0, 1)


def acceptance(proposals, predictions, output_limit, eos_token=None):
    """Greedy verification; all K+1 prediction rows were actually executed.

    A correction or bonus is emitted only if the output budget allows it.
    Reaching EOS terminates emission, even when later proposal slots exist.
    The final emitted token is pending input for the next transaction.
    """
    require(len(predictions) == len(proposals) + 1, "need K+1 verifier rows")
    require(type(output_limit) is int and output_limit > 0, "positive output limit required")
    emitted, kinds = [], []
    reached = [0] * len(proposals)
    accepted_slots = [0] * len(proposals)
    accepted = 0
    for j, proposal in enumerate(proposals):
        if len(emitted) >= output_limit:
            break
        reached[j] = 1
        if proposal != predictions[j]:
            emitted.append(predictions[j]); kinds.append("correction")
            break
        accepted += 1
        accepted_slots[j] = 1
        emitted.append(proposal); kinds.append("accepted")
        if proposal == eos_token:
            break
    else:
        if len(emitted) < output_limit and (not emitted or emitted[-1] != eos_token):
            emitted.append(predictions[-1]); kinds.append("bonus" if proposals else "target_only")
    return dict(accepted_prefix=accepted, emitted_tokens=emitted, emission_kinds=kinds,
                reached=reached, accepted_slots=accepted_slots,
                committed_outputs=len(emitted), correction_tokens=kinds.count("correction"),
                bonus_tokens=kinds.count("bonus"), target_only_tokens=kinds.count("target_only"),
                # A token is committed to output before it becomes a model input.
                retained_input_rows=len(emitted), pending_token=emitted[-1])


def eid(kind, row, layer=None):
    return f"{kind}:{row}" if layer is None else f"{kind}:{row}:{layer}"


def prefix_code(tokens):
    code = 7
    for token in tokens:
        code = (code * 257 + token + 1) % MOD
    return code


def route_id(pattern, absolute_row, layer, experts):
    if pattern == "reuse":
        return layer % experts
    if pattern == "unique":
        return absolute_row % experts
    if pattern == "alternating":
        return absolute_row % 3
    raise ValueError("unknown route pattern")


def reference_row(history, g, pattern):
    """Independent scalar HOST oracle; not the scheduler's event interpreter."""
    v = prefix_code(history)
    for layer in range(g.layers):
        resident = (v * 17 + prefix_code(history) * 3 + layer + 11) % MOD
        bank = route_id(pattern, len(history) - 1, layer, g.experts)
        v = (resident * (bank + 3) + 97 * (layer + 1)) % MOD
    return v, 1 + v % 251


def build_graph(history, inputs, g, pattern, route_mode):
    """Build a public synthetic causal DAG with explicit route release events.

    `history` precedes `inputs[0]` (the pending anchor). Attention's earlier
    position dependency is represented by resident-event ordering. The scalar
    arithmetic is a causal prefix surrogate, not GQA or recurrent decoder math.
    """
    require(route_mode in MODES, "unknown routing source")
    events = []
    prefix = list(history)
    for row, token in enumerate(inputs):
        prefix.append(token)
        events.append(dict(id=eid("input", row), kind="input", row=row, layer=-1,
                           deps=[], value=prefix_code(prefix), input_token=token,
                           engram_ids=[f"synthetic:{prefix_code(prefix)}:{i}"
                                       for i in range(g.engram_requests_per_row)]))
        for layer in range(g.layers):
            previous = eid("input", row) if layer == 0 else eid("expert", row, layer - 1)
            deps = [previous, eid("input", row)]
            if row:
                deps.append(eid("resident", row - 1, layer))
            events.append(dict(id=eid("resident", row, layer), kind="resident", row=row,
                               layer=layer, deps=list(dict.fromkeys(deps)), value_input=previous,
                               prefix_input=eid("input", row)))
            if route_mode == "current":
                source = eid("resident", row, layer)
            elif route_mode == "early_layer":
                source = eid("resident", row, 0)
            elif route_mode == "prev_token":
                source = eid("expert", row - 1, g.layers - 1) if row else None
            else:
                source = eid("resident", row - 1, 0) if row else None
            # Row zero's previous-token source is a committed initial state.
            events.append(dict(id=eid("route", row, layer), kind="route", row=row,
                               layer=layer, deps=[source] if source else [], source=source,
                               route_source=route_mode,
                               expert_id=route_id(pattern, len(prefix) - 1, layer, g.experts)))
            events.append(dict(id=eid("expert", row, layer), kind="expert", row=row,
                               layer=layer, deps=[eid("resident", row, layer), eid("route", row, layer)],
                               route_event=eid("route", row, layer)))
        events.append(dict(id=eid("head", row), kind="head", row=row, layer=g.layers,
                           deps=[eid("expert", row, g.layers - 1)]))
    return events


def validate_graph(events, g):
    ids = {e["id"] for e in events}
    require(len(ids) == len(events), "duplicate event ID")
    by_id = {e["id"]: e for e in events}
    rows = sorted({e["row"] for e in events})
    require(rows == list(range(len(rows))) and rows, "rows must be contiguous")
    for e in events:
        require(e["kind"] in {"input", "resident", "route", "expert", "head"}, "unknown event")
        require(all(d in ids for d in e["deps"]), "missing dependency")
        require(e["id"] not in e["deps"], "self dependency")
        kind, row, layer = e["kind"], e["row"], e["layer"]
        expected_id = eid(kind, row) if kind in ("input", "head") else eid(kind, row, layer)
        require(e["id"] == expected_id, "event identity mismatch")
        if kind == "input":
            require(layer == -1 and not e["deps"], "invalid input event")
        elif kind == "head":
            require(layer == g.layers and e["deps"] == [eid("expert", row, g.layers - 1)],
                    "invalid head dependency")
        else:
            require(0 <= layer < g.layers, "invalid layer")
        if kind == "resident":
            previous = eid("input", row) if layer == 0 else eid("expert", row, layer - 1)
            needed = {previous, eid("input", row)}
            if row:
                needed.add(eid("resident", row - 1, layer))
            require(set(e["deps"]) == needed and e["value_input"] == previous
                    and e["prefix_input"] == eid("input", row), "invalid resident dependency")
        if e["kind"] == "route":
            require(0 <= e["expert_id"] < g.experts, "expert ID out of range")
            row, layer, mode = e["row"], e["layer"], e["route_source"]
            require(mode in MODES, "unknown route source")
            source = (eid("resident", row, layer) if mode == "current" else
                      eid("resident", row, 0) if mode == "early_layer" else
                      eid("expert", row - 1, g.layers - 1) if mode == "prev_token" and row else
                      eid("resident", row - 1, 0) if mode == "prev_token_early" and row else None)
            require(e["source"] == source and e["deps"] == ([source] if source else []),
                    "route availability does not match causal source")
        if e["kind"] == "expert":
            route = by_id.get(e["route_event"])
            require(route and route["kind"] == "route" and route["row"] == e["row"]
                    and route["layer"] == e["layer"], "wrong route binding")
            require(e["route_event"] in e["deps"]
                    and eid("resident", e["row"], e["layer"]) in e["deps"],
                    "expert missing causal dependencies")
    require(len(events) == len(rows) * (2 + 3 * g.layers), "incomplete graph")
    return by_id, len(rows)


def schedule(events, g, policy, forced_order=None):
    """Execute finite staging; no expert request is issued before route release.

    One host event at a time. A load completes at its consuming event; measured
    PI/SD/SP durations and overlap are intentionally absent. `forced_order`
    audits a proposed schedule and rejects an unavailable-route prefetch.
    """
    by_id, rows = validate_graph(events, g)
    for slots in (policy.row_window, policy.expert_slots, policy.shared_slots):
        require(slots is None or type(slots) is int and slots >= 0, "invalid capacity")
    require(policy.row_window != 0, "zero row window")
    remaining = set(by_id)
    values, completed, live = {}, set(), {}
    consumers = Counter(d for e in events for d in e["deps"])
    expert_cache, shared_cache = OrderedDict(), OrderedDict()
    ever_loaded = set()
    counts = Counter({key: 0 for key in TRAFFIC})
    journal, route_records, union = [], [], set()
    peak = {"total": 0, "activations": 0, "expert_staging": 0, "shared_staging": 0,
            "transaction_state": 0, "metadata": rows * g.row_metadata_bytes,
            "engram_staging": 0}
    state_rows = set()
    loads = reloads = 0
    last_expert = None
    bank_size = max(g.shared_bytes_per_layer, g.head_bytes)

    def load(cache, key, capacity, byte_count, domain):
        nonlocal loads, reloads
        hit = capacity != 0 and key in cache
        if hit:
            cache.move_to_end(key)
        else:
            counts[domain] += byte_count
            if domain == "pi_expert":
                loads += 1
                reloads += key in ever_loaded
                ever_loaded.add(key)
            if capacity != 0:
                if capacity is not None and len(cache) >= capacity:
                    cache.popitem(last=False)
                cache[key] = byte_count
        return hit

    def memory(expert_scratch=0, shared_scratch=0, engram=0):
        now = dict(activations=sum(live.values()),
                   expert_staging=max(sum(expert_cache.values()), expert_scratch),
                   shared_staging=max(sum(shared_cache.values()) if policy.shared_slots is None
                                      else len(shared_cache) * bank_size, shared_scratch),
                   transaction_state=len(state_rows) * g.state_bytes_per_row,
                   metadata=rows * g.row_metadata_bytes, engram_staging=engram)
        total = g.resident_base_bytes + sum(now.values())
        peak["total"] = max(peak["total"], total)
        for k, v in now.items():
            peak[k] = max(peak[k], v)
        if policy.live_limit_bytes is not None:
            require(total <= policy.live_limit_bytes, "finite live-buffer capacity exceeded")
        return total

    memory()
    while remaining:
        # Fixed contiguous row tiles: later tiles cannot borrow future route IDs.
        first_row = min(by_id[i]["row"] for i in remaining)
        width = policy.row_window or rows
        tile_end = min(rows, (first_row // width + 1) * width)
        ready = [by_id[i] for i in remaining if by_id[i]["row"] < tile_end
                 and all(d in completed for d in by_id[i]["deps"])]
        require(ready, "dependency cycle or row-window deadlock")
        if forced_order is not None:
            require(len(journal) < len(forced_order), "incomplete proposed schedule")
            choice = forced_order[len(journal)]
            require(choice in {e["id"] for e in ready},
                    "required route/input is not yet available or finite row window violated")
            e = by_id[choice]
        else:
            # Finish resident/reveal wave before grouping ready experts of a layer.
            def order(e):
                kind = e["kind"]
                phase = {"input": 0, "resident": 1, "route": 2, "expert": 3, "head": 4}[kind]
                key = (e["layer"], values.get(e.get("route_event"), -1))
                affinity = (0 if key == last_expert else 1, key[1]) if policy.regroup and kind == "expert" else (0, e["row"])
                return (e["layer"], phase, affinity, e["row"], e["id"])
            e = min(ready, key=order)
        i, row, layer, kind = e["id"], e["row"], e["layer"], e["kind"]
        before = dict(counts)
        expert_scratch = shared_scratch = engram = 0
        if kind == "input":
            values[i] = e["value"]
            # Reserve the entire row's rollback/KV allowance at admission.
            state_rows.add(row)
            counts["pi_input"] += g.input_row_bytes
            counts["sd_engram"] += len(e["engram_ids"]) * g.engram_request_bytes
            # Serial SD requests into one accumulator; no dedup assumed.
            engram = g.engram_request_bytes if e["engram_ids"] else 0
        elif kind == "resident":
            values[i] = (values[e["value_input"]] * 17 + values[e["prefix_input"]] * 3 + layer + 11) % MOD
            load(shared_cache, ("shared", layer), policy.shared_slots,
                 g.shared_bytes_per_layer, "pi_shared")
            shared_scratch = g.shared_bytes_per_layer
        elif kind == "route":
            values[i] = e["expert_id"]
        elif kind == "expert":
            expert = values[e["route_event"]]
            key = (layer, expert)
            union.add(key)
            hit = load(expert_cache, key, policy.expert_slots, g.expert_bytes, "pi_expert")
            expert_scratch = g.expert_bytes
            values[i] = (values[eid("resident", row, layer)] * (expert + 3) + 97 * (layer + 1)) % MOD
            last_expert = key
            ready_index = next(j["ordinal"] for j in journal if j["id"] == e["route_event"])
            route_records.append(dict(row=row, layer=layer, expert_id=expert,
                                      source=by_id[e["route_event"]]["source"],
                                      ready_ordinal=ready_index, load_or_hit_ordinal=len(journal),
                                      deadline_ordinal=len(journal), cache_hit=hit,
                                      logical_lead_events=len(journal) - ready_index - 1,
                                      # No latency assumption is hidden in this logical deadline.
                                      physical_deadline_ticks=None, physical_deadline_met=None))
        else:
            values[i] = 1 + values[e["deps"][0]] % 251
            load(shared_cache, ("head", 0), policy.shared_slots, g.head_bytes, "pi_head")
            shared_scratch = g.head_bytes
        live[i] = g.activation_bytes if kind in ("resident", "expert") else 8
        # Allocate output before freeing inputs (conservative lifetimes).
        live_bytes = memory(expert_scratch, shared_scratch, engram)
        for dep in e["deps"]:
            consumers[dep] -= 1
            if consumers[dep] == 0:
                live.pop(dep, None)
        if consumers[i] == 0:
            live.pop(i, None)
        journal.append(dict(ordinal=len(journal), id=i, live_bytes=live_bytes,
                            traffic={k: counts[k] - before[k] for k in TRAFFIC}))
        remaining.remove(i); completed.add(i)
    if forced_order is not None:
        require(len(journal) == len(forced_order), "extra scheduled event")
    predictions = [values[eid("head", row)] for row in range(rows)]
    state_signatures = [values[eid("expert", row, g.layers - 1)] for row in range(rows)]
    return dict(traffic=dict(counts), total_bytes=sum(counts.values()),
                expert_loads=loads, expert_reloads=reloads,
                expert_union_by_layer=[sorted(b for l, b in union if l == layer) for layer in range(g.layers)],
                predictions=predictions, state_signatures=state_signatures,
                live_peak_bytes=peak, route_records=route_records, journal=journal,
                executable_host_fixture=True,
                hardware_executable=False, logical_route_deadlines_met=True)


def validate_trace(trace):
    require(trace.get("schema") == SCHEMA, "unknown schema")
    require(trace.get("evidence") == "HOST", "trace must declare HOST instrumentation")
    require(trace.get("data_status") == "UNCLEAN", "UNCLEAN label required")
    require(trace.get("role") == "public_synthetic", "only public synthetic input is supported in v1; never train/lockbox")
    require(isinstance(trace.get("residuals"), list) and trace["residuals"], "residuals required")
    g = Geometry(**trace["geometry"])
    require(type(trace["width"]) is int and trace["width"] in (1, 2, 4, 8), "unsupported width")
    history = list(trace["initial_prompt"])
    require(history, "pending anchor required")
    for step in trace["steps"]:
        require(len(step["proposals"]) <= trace["width"], "proposal width exceeded")
        require(len(step["inputs"]) == len(step["proposals"]) + 1, "bonus row missing")
        require(step["inputs"][1:] == step["proposals"], "wrong verify branch inputs")
        require(step["inputs"][0] == history[-1], "pending anchor mismatch")
        require(step["history_digest"] == digest(history), "transaction history mismatch")
        by_id, row_count = validate_graph(step["events"], g)
        require(row_count == len(step["inputs"]), "input/graph row count mismatch")
        branch = history[:-1]
        for row, token in enumerate(step["inputs"]):
            branch.append(token)
            event = by_id[eid("input", row)]
            require(event["input_token"] == token and event["value"] == prefix_code(branch),
                    "branch input binding mismatch")
            require(len(event["engram_ids"]) == g.engram_requests_per_row, "Engram request count mismatch")
        require(len(step["serial_graphs"]) == len(step["serial_emitted_tokens"]) ==
                len(step["serial_state_signatures"]), "serial denominator mismatch")
        for graph, token in zip(step["serial_graphs"], step["serial_emitted_tokens"]):
            serial_ids, serial_rows = validate_graph(graph, g)
            require(serial_rows == 1, "serial baseline needs one row per committed output")
            serial_input = serial_ids[eid("input", 0)]
            require(serial_input["input_token"] == history[-1] and serial_input["value"] == prefix_code(history),
                    "serial input binding mismatch")
            history.append(token)
        require(step["serial_after_history_digest"] == digest(history), "serial post-transaction mismatch")
    require(trace["expected_output_digest"] == digest(history[len(trace["initial_prompt"]):]),
            "trace output digest mismatch")
    return g


def analyze(trace, policy):
    g = validate_trace(trace)
    aggregate = Counter()
    slots, reached, accepted = ([0] * trace["width"] for _ in range(3))
    peaks = Counter()
    leads = Counter()
    step_results = []
    all_tokens = []
    for step in trace["steps"]:
        out = schedule(step["events"], g, policy)
        commit = acceptance(step["proposals"], out["predictions"], step["output_limit"], step.get("eos_token"))
        require(commit["emitted_tokens"] == step["serial_emitted_tokens"], "finite execution disagrees with serial outputs")
        require(out["state_signatures"][:commit["retained_input_rows"]] == step["serial_state_signatures"],
                "finite execution disagrees with serial committed state")
        require(commit == step["commit"], "acceptance receipt mismatch")
        serial_bytes = 0
        serial_traffic = Counter()
        for graph in step["serial_graphs"]:
            ref = schedule(graph, g, SERIAL)
            serial_bytes += ref["total_bytes"]
            serial_traffic.update(ref["traffic"])
        for k in TRAFFIC:
            aggregate[k] += out["traffic"][k]
            aggregate["serial_" + k] += serial_traffic[k]
        aggregate.update(dict(verify_steps=1, verifier_rows=len(step["inputs"]),
                              proposal_slots=len(step["proposals"]), accepted_tokens=commit["accepted_prefix"],
                              committed_outputs=commit["committed_outputs"],
                              correction_tokens=commit["correction_tokens"], bonus_tokens=commit["bonus_tokens"],
                              target_only_tokens=commit["target_only_tokens"],
                              total_bytes=out["total_bytes"], serial_total_bytes=serial_bytes,
                              expert_loads=out["expert_loads"], expert_reloads=out["expert_reloads"],
                              expert_union_count=sum(map(len, out["expert_union_by_layer"])),
                              route_requests=len(out["route_records"]),
                              input_rows=len(step["inputs"]),
                              engram_requests=len(step["inputs"]) * g.engram_requests_per_row))
        for i in range(len(step["proposals"])):
            slots[i] += 1; reached[i] += commit["reached"][i]; accepted[i] += commit["accepted_slots"][i]
        for k, value in out["live_peak_bytes"].items():
            peaks[k] = max(peaks[k], value)
        leads.update(str(r["logical_lead_events"]) for r in out["route_records"])
        all_tokens.extend(commit["emitted_tokens"])
        step_results.append(dict(step=step["id"], commit=commit, schedule=out,
                                 serial_total_bytes=serial_bytes))
    require(aggregate["committed_outputs"] > 0, "zero output denominator")
    ratio = aggregate["total_bytes"] / aggregate["committed_outputs"]
    serial_ratio = aggregate["serial_total_bytes"] / aggregate["committed_outputs"]
    return dict(schema=SCHEMA, evidence="HOST", accounting_evidence="SIM", data_status="UNCLEAN",
                residuals=trace["residuals"], fixture=trace["fixture"], width=trace["width"],
                route_mode=trace["route_mode"], policy=asdict(policy), counts=dict(aggregate),
                bytes_per_committed_output=ratio, serial_bytes_per_committed_output=serial_ratio,
                traffic_ratio_to_serial=ratio / serial_ratio,
                byte_policy_verdict="REJECT" if ratio >= serial_ratio else "BYTE_ONLY_SURVIVOR",
                speed_verdict="NOT_ESTABLISHED", target_acceptance_measured=False,
                output_digest=digest(all_tokens), live_peak_bytes=dict(peaks),
                logical_route_lead_event_histogram=dict(leads),
                positions=[dict(position=i + 1, proposal_slots=slots[i], reached=reached[i], accepted=accepted[i],
                                conditional_acceptance=accepted[i] / reached[i] if reached[i] else None,
                                sparse_tail=reached[i] < 30) for i in range(trace["width"])],
                steps=step_results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy", choices=[p.name for p in POLICIES], default="finite_w2_c1")
    args = parser.parse_args()
    result = analyze(json.loads(args.trace.read_text()), next(p for p in POLICIES if p.name == args.policy))
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
