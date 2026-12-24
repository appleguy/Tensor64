"""Run an ordinary control or an explicitly selected matched comparison."""

import os
from pathlib import Path
import re
import sys

project = Path(workflow.basedir).resolve().parent
sys.path.insert(0, str(project))
from experiments.compass import ARMS, LOOKS, LONG_LOOKS
from n1data.megatron import PACKING as NATIVE_PACKING
from experiments.matched import destination
from experiments.production import WIDTHS, graph, order_after
from training.identity import check_arm

home = Path(os.environ.get("N1_HOME", "..")).resolve()
pair = config.get("pair")
target = str(config.get("target", "16384"))
train_slots = str(config.get("train_slots", 1))
ordinary = str(config.get("ordinary", 1))
screen = str(config.get("screen", "none"))
reference = str(config.get("reference", "none"))
continuation = reference != "none"
sustained = str(config.get("sustained", 0))
if sustained not in ("0", "1"):
    raise ValueError("sustained must be 0 or 1")
steps = LONG_LOOKS if sustained == "1" else tuple(LOOKS)
if sustained == "1":
    if ordinary != "1" or continuation or screen != "none":
        raise ValueError("long schedule requires a fresh ordinary arm")
elif continuation:
    if (ordinary != "1" or target not in {str(step) for step in LOOKS[1:]}
            or re.fullmatch(r"[0-9a-f]{64}", reference) is None):
        raise ValueError("a continuation requires a scored CE digest and a later target")
elif ordinary not in ("0", "1") or (ordinary == "1" and target != str(LOOKS[0])):
    raise ValueError("ordinary=1 only permits the first training leg")
active = ("ce",) if ordinary == "1" else ARMS
if not isinstance(pair, str) or re.fullmatch(r"[a-f0-9]{64}", pair) is None:
    raise ValueError("Expected a Compass pair ID of 64 lowercase hex digits")
if target not in {str(step) for step in steps}:
    raise ValueError("Compass target must be a milestone on the requested schedule")
if train_slots not in ("1", "2"):
    raise ValueError("Compass train_slots must be 1 or 2")

issued = home / "compass" / pair
states = {side: check_arm(issued / side) for side in active}
for side, state in states.items():
    resolved = state["resolved"]
    if (resolved.get("data", {}).get("packing") == NATIVE_PACKING) != (sustained == "1"):
        raise ValueError("issued data and requested schedule disagree")
    if resolved.get("screen", {}).get("name", "none") != screen:
        raise ValueError("requested screen does not match issued arm")
    if "screen" in resolved and (ordinary != "1" or continuation or target != str(LOOKS[0])):
        raise ValueError("ordinary screen is restricted to the first look")
    if (state["arm"], resolved.get("study"), resolved.get("pair"),
        resolved.get("variant"), resolved.get("updates")) != ("ctrl", "n1-compass", pair, side, steps[-1]):
        raise ValueError("Compass arm does not identify the requested pair")
sides = {state["run_id"]: side for side, state in states.items()}
if len(sides) != len(active) or pair in sides:
    raise ValueError("Compass runs must have distinct identities")

requires = graph(compass=True, continuation=continuation, steps=steps)
if continuation:
    # Existing checkpoint evidence is a source, never a job or mutable output.
    del requires["train4096"]
ordered = order_after(compass=True, steps=steps)
stamp = str(home / "runs" / "{run_id}" / "done" / "{stage}.json")
matched_file = str(destination(home, pair, LOOKS[0]).with_name("look{step}.json"))
pair_files = [str(issued / "pair.json"), str(issued / "kd1" / "kd.json")]
previous_look = {f"train{step}": previous for previous, step in zip(steps, steps[1:])}
training = {f"train{step}" for step in steps}
first_score = {f"look{step}-doc{WIDTHS[0]}": f"look{step}-doc{WIDTHS[-1]}" for step in steps}


def arm_stamp(side, stage):
    return stamp.format(run_id=states[side]["run_id"], stage=stage)


def scheduling_inputs(wildcards):
    stage, side = wildcards.stage, sides[wildcards.run_id]
    inputs = []
    if stage in ordered:
        inputs.append(arm_stamp(side, ordered[stage]))
    if stage in previous_look and ordinary == "0":
        inputs.append(matched_file.format(step=previous_look[stage]))
    if side == "kd1":
        if stage in first_score:
            inputs.append(arm_stamp("ce", first_score[stage]))
        if train_slots == "1" and stage in training:
            inputs.append(arm_stamp("ce", stage))
    return inputs


rule compass:
    input:
        arm_stamp("ce", "look" + target) if continuation or screen != "none" or sustained == "1" else
        arm_stamp("ce", "train" + target) if ordinary == "1" else matched_file.format(step=target)


rule compass_stage:
    input:
        pair = lambda w: pair_files if sides[w.run_id] == "kd1" else pair_files[:1],
        manifest = lambda w: str(issued / sides[w.run_id] / "resolved.json"),
        graph = lambda w: str(issued / sides[w.run_id] / "model.keras.json"),
        prior = lambda w: [stamp.format(run_id=w.run_id, stage=stage) for stage in requires[w.stage]],
        serial = scheduling_inputs
    output: stamp
    wildcard_constraints:
        run_id = "(?:" + "|".join(sides) + ")",
        stage = "(?:" + "|".join(requires) + ")"
    params:
        python = sys.executable,
        package = str(project),
        root = str(home),
        predecessor = ["--ce-reference", reference] if continuation else [],
        arm = lambda w: str(issued / sides[w.run_id])
    shell:
        "cd {params.package:q} && {params.python:q} -B -m experiments.production --home {params.root:q} "
        "--arm-dir {params.arm:q} --stage {wildcards.stage:q} --out {output:q} {params.predecessor:q} {input.prior:q}"


rule paired_result:
    input:
        pair = pair_files,
        arms = lambda w: [arm_stamp(side, f"look{w.step}") for side in ARMS]
    output: matched_file
    wildcard_constraints:
        step = "(?!)" if ordinary == "1" else "(?:" + "|".join(map(str, LOOKS)) + ")"
    params:
        python = sys.executable,
        package = str(project),
        root = str(home),
        pair = pair
    shell:
        "cd {params.package:q} && {params.python:q} -B -m experiments.matched --home {params.root:q} "
        "--pair {params.pair:q} --target {wildcards.step:q} --write"
