"""Prefill-only router validation in the linked projection input union.

Inputs are the admitted whole and cold/split documents and a bound Memory.
This emits obligations for the synchronous reader, never a receipt. A failed
post retains ownership until a positive drain, even on the CPU rescore path.
"""
from pathlib import Path
from types import SimpleNamespace

from codesign.tick_e2e import workspace_reuse as reuse
from joint_decision_v8 import Memory
from joint_precision_v8 import warm_rows
from joint_split_schedule import selected_tables, validate_actions
from joint_whole_schedule import native_source
from v6_tile_geometry import tile_capacity

# Exact sizeof and alignments of the fields in joint_router_v6.jrt_space.
# "reference" is the CPU-readable score copy. Final F32 rescoring uses the
# retained native buffer. Different kernels must supply their own adapter.
ROUTER_LAYOUT = dict(matrix=(36912, 16), activation=(1536, 16), output=(96, 16),
                     reference=(96, 16), bounds=(192, 16))


def _attention(cold, split, layers):
    """Keep the last selected O release even when Q/K/V/O form one run."""
    order = [(i, role) for i in layers for role in "qkvo"]
    selected, groups = selected_tables(split, cold, order)
    chunks = {}
    for c in selected["chunks"]:
        chunks.setdefault(c["id"], []).append(c)
    by_role = {(g["layer"], g["role"]): g for g in groups["groups"]}
    for i in layers:
        events = []
        for role in "qkvo":
            group = by_role[i, role]
            packets = group["requests"]
            cursor = 0
            for c in chunks.get(group["id"], ()):
                n = c["count"]
                if (c["backend"] != "split" or c["first"] != cursor or
                        type(n) is not int or not 0 < n <= len(packets)-cursor):
                    raise ValueError("unsupported or incomplete attention split")
                validate_actions(n, c["actions"])
                events.extend(f'{packets[cursor+j]["id"]}.{op}' for j, op, _, _ in c["actions"])
                cursor += n
            if cursor != len(packets):
                raise ValueError("missing last attention release")
        output = by_role[i, "o"]["requests"] or by_role[i, "q"]["requests"]
        if not output or output[-1]["role"] != "o":
            raise ValueError("no final O consumer")
        yield events, output[-1]["id"] + ".RELEASE"


def _binding(whole, linked, memory):
    # Memory has no symbol for projection_input. The caller supplies actual
    # sized ELF symbols independently of the proposed reuse authorization.
    if not isinstance(memory, Memory):
        raise ValueError("missing bound decision memory")
    position = SimpleNamespace(arena=tuple(linked["jp_landing_arena"]), landing=tuple(linked["hp_second"]))
    doc = {k: list(span) for k, span in memory.cart.items()}
    doc["landing_count"] = memory.count
    if memory.read_only_arena is not None:
        doc["read_only_arena"] = list(memory.read_only_arena)
    if Memory.bind(doc, whole["layout"], position) != memory:
        raise ValueError("selected decision memory differs from the linked plan")
    primary = memory.layout[0]
    base, end = linked["buffer"]
    if base != primary[0] or end < primary[1]:
        raise ValueError("selected primary differs from the linked buffer")
    # Both are arrays of TILE inputs. A short alias inside either array is
    # never an independently acquired projection workspace.
    start, stop = linked["projection_input"]
    gate, limit = linked["packed_gate_input"]
    if stop-start != limit-gate or stop-start != 53760:
        raise ValueError("projection and gate input arrays differ in extent")


def _resident_o(waves, cold, memory, layer):
    """Recheck the prior fill identity and the repeated tile's release."""
    if tuple(map(tuple, waves["layout"])) != memory.layout:
        raise ValueError("warm projection uses another landing")
    wave, = (w for w in waves["waves"] if w["layer"] == layer and w["role"] == "o")
    fill, = (g for g in cold["groups"] if g["id"] == f"cold.{layer}.o")
    for p, q in zip(wave["packets"], fill["requests"], strict=True):
        if (p["lba"], p["source"], p["bytes"], p["valid"], p["row"]) != (
                q["lba"], q["cart"], q["pi_bytes"], q["valid_bytes"], q["row"]):
            raise ValueError("warm output differs from prior fill")
    source = Path(__file__).with_name("attention_actions.inc").read_text()
    rams = wave.get("active_landings", memory.count)
    if type(rams) is not int or not 1 <= rams <= memory.count:
        raise ValueError("warm output exceeds bound landings")
    after = wave["after"]
    if ([row[0] for row in after] != [f"drain.o{layer}", f"residual{layer}",
                                       f"ffn_norm{layer}", f"router{layer}"] or
            wave["end"] > after[0][1] or
            any(a[2] > b[1] for a, b in zip(after, after[1:])) or
            any(a[1] > a[2] for a in after)):
        raise ValueError("missing warm output drain before routing")
    rows = warm_rows(wave["actions"], source, "jg_o_early", rams=rams)
    if len(rows) != 4*len(wave["packets"]):
        raise ValueError("incomplete warm output")
    events = [f"warm.{layer}.o.{i}.{op}" for i, op, _, _ in rows]
    return events, events[-1]


def _window(layer, count, attention, groups, linked, parts):
    # Native tables are a catalog. The reader orders norm and router after
    # project_matrix's O drain and before the expert branch (whole_v6.sequence).
    events, o_release = attention
    prior = events[0]
    drain = f"{o_release.split('.')[0]}.{layer}.o.drain"
    events.append(drain)
    for role in ("ffn_norm", "router"):
        g = groups[f"{role}.{layer}"]
        if g["layer"] != layer or g["role"] != role or g["kind"] != "native":
            raise ValueError("incorrect native router admission")
        events.extend(f'{g["requests"][j]["id"]}.{op}' for j, op, _, _ in g["actions"])
    ready = events[-1]
    gate = groups[f"experts.{layer}.gate"]
    if gate["kind"] != "expert" or gate["layer"] != layer or gate["role"] != "gate":
        raise ValueError("missing next expert admission")
    bind = gate["id"] + ".bind"

    # Per-row prep stays inside the route loop. Its packed inputs survive
    # across the remaining rows and may never share the validation storage.
    # Acquire at the first store. The packer's WB occurs after the final
    # matrix store, before certification and the first router launch.
    events.extend(("pack", "matrix_written", "certify"))
    transfers = [reuse.Transfer("matrix", "matrix_written", f"row.{count-1}.halt_dma", False)]
    for t in range(count):
        row = f"row.{t}."
        events.extend(row + op for op in ("prepare", "act_written", "output_prepare",
                                          "act_dma", "act_join", "start",
                                          "halt_dma", "result_dma", "result_join",
                                          "rescore", "rank_softmax", "gate_prep"))
        # jrt_scores performs both cache operations before the first SP
        # transfer. Enclose the later result DMA from that first WBINV.
        transfers.extend((reuse.Transfer("activation", row+"act_written", row+"act_join", False),
                          reuse.Transfer("output", row+"output_prepare", row+"result_join", True)))
    last = f"row.{count-1}."
    # The packed matrix is immutable across all launches, written back once.
    events.extend(("release", bind))
    home = linked["projection_input"]
    holds = [reuse.Hold("attention", home, prior, drain),
             reuse.Hold("native", linked["buffer"], ready, last+"rescore"),
             reuse.Hold("packed_gate_input", linked["packed_gate_input"], "row.0.gate_prep", bind),
             reuse.Hold("expert", home, bind, bind)]
    workspace = reuse.Hold("router", home, "pack", "release")
    boundaries = reuse.check_window(events, workspace, parts, holds, transfers)
    obligations = []
    for b in boundaries:
        t = transfers[b.ticket-1]
        event = t.issue if b.phase.name.startswith("BEFORE_") else t.joined
        obligations.append(dict(ticket=b.ticket, part=t.part, event=event, phase=b.phase.name,
                                actions=[[a.op.name, a.address, a.size] for a in b.actions]))
    return dict(layer=layer, rows=count, prior_release=o_release, drain=drain,
                native_ready=ready, acquire=workspace.first, native_last=last+"rescore",
                last_join=last+"result_join", last_use=last+"rank_softmax",
                first_gate_prep="row.0.gate_prep", release=workspace.last,
                before=bind, cache_boundaries=obligations)


def plan_router_workspace(whole, split, linked, *, grant, layout, prefill, memory, cold,
                          tile=None, waves=None):
    """Require the exact 38,832-byte jrt_space ABI, including member offsets.

    Only the selected split and native actions are static schedule evidence.
    O drain, ordered reader calls and per-row SP/DMA joins are positive runtime
    obligations. CPU fallback here is a preflight decision, never a timeout.
    Pass actual per-layer routed counts for one tile. The b18 caller binds
    eleven 23-row layers and one CPU singleton. The guest independently checks
    position, layer and count before pack. This API never enables decode.
    """
    try:
        capacity = tile_capacity()
        active = split.get("active_demand", False)
        if active and (type(tile) is not int or tile not in (0, 1)):
            raise ValueError("missing active tile binding")
        if not active and tile not in (None, 0):
            raise ValueError("unexpected repeated tile")
        if active and (prefill[-1] != tile or (tile == 1 and not waves)):
            raise ValueError("wrong final-layer demand or missing warm release")
        if (not prefill or any(type(n) is not int or not 1 <= n <= capacity
                               for n in (prefill[:-1] if active else prefill)) or max(prefill) < 2):
            raise ValueError("no multi-row prefill")
        _binding(whole, linked, memory)
        if (tuple(split["landing"]) != memory.layout[0] or split["landing"] != cold["landing"]
                or not whole["image"] == cold["image"] == split["image"]):
            raise ValueError("unbound image, layout or tile order")
        groups = {g["id"]: g for g in whole["groups"]}
        if (len(groups) != len(whole["groups"]) or
                len(prefill) != sum(g["role"] == "router" for g in groups.values())):
            raise ValueError("ambiguous router layer count")
        cap = whole["native_capacity"]
        cart, end = memory.cart["native_cart"]
        scratch, _ = native_source((g for g in groups.values() if g["kind"] == "native"),
                                   cap, cart)
        if (not 0 < cap <= end-cart or scratch != linked["scratch"][0]+64 or
                scratch+cap+64 > linked["scratch"][1]):
            raise ValueError("unbound native scratch")
        excluded = [linked[k] for k in ("buffer", "jp_landing_arena", "scratch", "tile",
                                         "gate_input", "head_scores", "strip_raw", "q4s_raw", "raw")]
        excluded.extend(memory.layout)
        if memory.read_only_arena:
            excluded.append(memory.read_only_arena)
        if layout != ROUTER_LAYOUT:
            raise ValueError("validation layout differs from the certified fields")
        parts = reuse.place(linked["projection_input"], grant, ROUTER_LAYOUT,
                            alignment=64, exclusions=excluded)
        windows = []
        layers = range(len(prefill))
        for i, attention in zip(layers, _attention(cold, split, layers), strict=True):
            if prefill[i] <= 1:
                continue
            if tile == 1:
                attention = _resident_o(waves, cold, memory, i)
            norm = groups[f"ffn_norm.{i}"]["call_bytes"]
            weights = groups[f"router.{i}"]["call_bytes"]
            if (norm != 768*4 or weights != 24*norm
                    or weights > linked["buffer"][1]-linked["buffer"][0]):
                raise ValueError("router shape exceeds linked storage")
            windows.append(_window(i, prefill[i], attention, groups, linked, parts))
        plan = dict(mode="validate", reason="", workspace=list(grant),
                    parts={k:list(v) for k,v in parts.items()}, windows=windows)
        if tile is not None:
            plan["tile"] = tile
        return plan
    except (KeyError, TypeError, ValueError, IndexError, AttributeError) as exc:
        return dict(mode="cpu", reason=str(exc), workspace=None, parts={}, windows=[])
