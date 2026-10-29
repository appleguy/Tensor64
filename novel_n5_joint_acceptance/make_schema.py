#!/usr/bin/env python3
"""Build the trace's structural schema; joint_trace.py enforces semantics too."""
import json
from dataclasses import asdict
from pathlib import Path
from joint_trace import Geometry, SCHEMA, MODES


def obj(properties, required=None, **more):
    return dict(type="object", properties=properties,
                required=list(properties) if required is None else required, **more)


def arr(items):
    return dict(type="array", items=items)


def build():
    integer = dict(type="integer", minimum=0)
    text = dict(type="string")
    token_list = arr(integer)
    event = obj(dict(id=text, kind=dict(enum=["input", "resident", "route", "expert", "head"]),
                     row=integer, layer=dict(type="integer", minimum=-1), deps=arr(text),
                     value=integer, input_token=integer, engram_ids=arr(text),
                     value_input=text, prefix_input=text, route_source=dict(enum=list(MODES)),
                     source=dict(type=["string", "null"]), expert_id=integer, route_event=text),
                required=["id", "kind", "row", "layer", "deps"])
    event["allOf"] = [dict(**{"if": {"properties": {"kind": {"const": kind}}}},
                          then={"required": names}) for kind, names in [
        ("input", ["value", "input_token", "engram_ids"]),
        ("resident", ["value_input", "prefix_input"]),
        ("route", ["route_source", "source", "expert_id"]),
        ("expert", ["route_event"])]]
    commit = obj(dict(accepted_prefix=integer, emitted_tokens=token_list,
                      emission_kinds=arr(dict(enum=["accepted", "correction", "bonus", "target_only"])),
                      reached=arr(dict(enum=[0, 1])), accepted_slots=arr(dict(enum=[0, 1])),
                      committed_outputs=dict(type="integer", minimum=1), correction_tokens=integer,
                      bonus_tokens=integer, target_only_tokens=integer, retained_input_rows=integer,
                      pending_token=integer))
    step = obj(dict(id=text, history_digest=text, proposals=token_list, inputs=token_list,
                    output_limit=dict(type="integer", minimum=1), eos_token=dict(type=["integer", "null"]),
                    commit={"$ref": "#/$defs/commit"}, events=arr({"$ref": "#/$defs/event"}),
                    serial_graphs=arr(arr({"$ref": "#/$defs/event"})), serial_emitted_tokens=token_list,
                    serial_state_signatures=token_list, serial_after_history_digest=text))
    schema = obj(dict(schema=dict(const=SCHEMA), evidence=dict(const="HOST"), accounting_evidence=dict(const="SIM"),
                      data_status=dict(const="UNCLEAN"), role=dict(const="public_synthetic"), fixture=text,
                      route_mode=dict(enum=list(MODES)), width=dict(enum=[1, 2, 4, 8]),
                      residuals=dict(type="array", minItems=1, items=text),
                      geometry=obj({k: integer for k in asdict(Geometry())}, additionalProperties=False),
                      steps=arr({"$ref": "#/$defs/step"}), initial_prompt=token_list,
                      expected_output_digest=text, pins=dict(type="object")),
                 description="HOST public synthetic trace; byte geometry and memory are assumptions; no target model acceptance.")
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema["$defs"] = dict(event=event, commit=commit, step=step)
    return schema


if __name__ == "__main__":
    Path("trace.schema.json").write_text(json.dumps(build(), indent=2) + "\n")
