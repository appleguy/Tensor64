"""Bind the solver's route-free per-layer PI programs to the V8 reader."""
from dataclasses import dataclass
import json

import joint_precision_v8 as precision
import ring_pi_v8 as rolling


@dataclass(frozen=True)
class Binding:
    layout: tuple
    expert: str
    bypass: str


def load(doc, description, token, choice, program_mask, *, credits=4):
    if (doc.get("schema") != "tick-mixed-issue-v1" or doc.get("image") != description["image"]
            or doc.get("q4s_mask") != program_mask):
        raise ValueError("mixed issue policy image or priced IMEM selection differs")
    layout = tuple(map(tuple, doc["layout"]))
    if layout != token.layout:
        raise ValueError("mixed PI and placed resident token use different landings")
    expert = {}
    bypass = {}
    layers = doc["layers"]
    for layer, row in zip(description["expert_layers"], layers, strict=True):
        group = layer["group"]
        if group != row["group"]:
            raise ValueError("mixed PI binding has the wrong current layer shape")
        gates = sum(p["role"] != "down" for p in layer["packets"])
        count = len(layer["packets"])
        checked = {}
        for stream, size in (("bypass", count), ("gate", gates), ("down", count-gates)):
            both = {}
            explicit = getattr(token, "memory", None) is not None
            rams = len(layout) if explicit else 2
            for arm in ((choice,) if explicit else ("control", "selected")):
                key = f"mixed_{stream}_{layer['layer']}_{arm}"
                raw = row[stream][arm]
                actions = tuple(map(tuple, raw))
                if stream == "bypass":
                    rolling.check(actions, size, key, rams, gates, credits=credits)
                else:
                    template = precision.action_source(
                        f"static const struct jg_action {key}[] = {{\n}};", actions, key)
                    actions = precision.warm_rows(raw, template, key, rams=rams)
                    if len(actions) != 4*size:
                        raise ValueError(f"{key}: incomplete resident stream")
                both[arm] = actions
            if not explicit and footprint(both["control"]) != footprint(both["selected"]):
                raise ValueError(f"{stream}: the matched arms change transfer slots")
            checked[stream] = both[choice]
        bypass.setdefault("roll", []).append(checked["bypass"])
        for stream in ("gate", "down"):
            expert.setdefault(stream, []).append(checked[stream])
    # Different packet shapes can select different PI schedules on relink.
    # Reserve one table per shape even if their sizing schedules coincide.
    shapes = [layer["group"] for layer in description["expert_layers"]]
    return Binding(layout, emit(expert, "mx_hit"), emit(bypass, "mx_bypass", shapes))


def footprint(rows):
    return [(req, cart, ram) for req, op, cart, ram in rows if op == "USE"]


def emit(streams, prefix, shapes=None):
    source = []
    arrays = {}
    for role, per_layer in streams.items():
        keys = list(zip(shapes if shapes is not None else [None]*len(per_layer),
                        per_layer, strict=True))
        for key in keys:
            if key in arrays:
                continue
            _, actions = key
            name = f"{prefix}_rows_{len(arrays)}"
            arrays[key] = name
            source.append(precision.action_source(
                f"static const struct jg_action {name}[] = {{\n}};", actions, name))
            slots = ",".join(str(ram) for _, _, ram in footprint(actions))
            source.append(f"static const uint8_t {name}_slots[] = {{{slots}}};")
        source.append(f"static const struct {{ const struct jg_action *rows; size_t n; "
                      f"const uint8_t *slots; }} {prefix}_{role}[] = {{")
        source.extend(f"    {{{name}, JV_LEN({name}), {name}_slots}},"
                      for name in map(arrays.__getitem__, keys))
        source.append("};")
    return "\n".join(source) + "\n"

# Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79.1
