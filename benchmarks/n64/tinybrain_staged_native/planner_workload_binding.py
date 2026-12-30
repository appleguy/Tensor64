"""Bind a known workload to historical services without supplying expert choices.

Refresh the compact measurements in this directory with the original archives:
PYTHONPATH=../../.. python3 -B planner_workload_binding.py --timed "$TIMED" --calibrate-b10 development/v6/b10-services.json
Ordinary resolve() needs only tracked inputs.
"""
import argparse
import json
from pathlib import Path

from codesign.tick_e2e.whole_policy import cuts
from joint_prompt_v8 import B10, Workload
from joint_workload_v6 import load
from router_choice_v6 import default_workload

HERE = Path(__file__).resolve().parent
DEV = HERE / "development/v6"
SOURCE = DEV / "b10-workload.json"
SERVICES = DEV / "b10-services.json"
SCHEMA = "tinybrain-aggregate-services-v1"
FIXED = "fixed-slots/JOINT-B10-FILL-SCORE.json"
SEQUENTIAL = "staged-resident-b10/b10-frequency/SIM-SCORE.json"


def read(path):
    return json.loads(path.read_text())


def identity(path):
    w = load(path)
    return Workload(w.name, w.prompt, w.cap)


def fields(row, names):
    return {name: row[name] for name in names.split()}


def capture(run):
    value, = run["captures"].values()
    return value["result"]


def aggregate(doc, fixed, sequential):
    """Pair the first warm observations and export only their counters.

    The receipts lack a full prompt fingerprint. Matching the first two
    outputs checks continuity, while prompt identity relies on the named
    capture producers and the tracked source checked by calibrate().
    """
    pair = None
    for arm, tag in ((fixed, "TBJK"), (sequential, "TBF0")):
        terminal = (f"{tag},END,prompt={len(B10.prompt)},steps={B10.cap},"
                    "stop=1,bad=0,drain=1,release=1")
        if (arm["terminal"] != terminal or not arm["physical"] or arm["hz"] != 46875000
                or arm["packed"]["lba"] != doc["image_lba"] or arm["phases"][2]["i"] != 2
                or arm["media"]["lba"] != fixed["media"]["lba"]):
            raise ValueError("expected matched b10 service captures")
        ids = arm.get("ids", {})
        observed = ids.get("prefill"), ids.get("t1")
        phase = arm["phases"][2]
        if (any(type(token) is not int or token < 0 for token in observed)
                or observed != (phase.get("input"), phase.get("output"))
                or (pair is not None and observed != pair)):
            raise ValueError("b10 prefill and first warm decision disagree")
        pair = observed
    p, h = (arm["phases"][2] for arm in (fixed, sequential))
    op = p["operators"]
    operators = {}
    for role in ("gate", "down"):
        r = op[role]
        operators[role] = dict(count=dict(outside=r["wall"]-r["reader"], sd=r["sd"], pi=r["pi"]),
                               reads=r["reads"], pi_bytes=r["sectors"]*doc["sector_bytes"])
    a = op["activation"]
    operators["activation"] = dict(count=dict(outside=a["wall"]-a["reader"]))
    return dict(native_lba=fixed["media"]["lba"],
                native={k: fields(op[k], "reads chunks sectors wall reader sd pi copy")
                        for k in ("embed", "norms", "router")},
                transfer=fields(p, "pi_bytes direct_bytes"),
                expert=fields(p["resident_expert"], "bypass bypass_bytes hits hit_bytes"),
                timing=dict(operators=operators, rail_count=fields(p["rail"], "join"), pi_calls=p["calls"]),
                head=dict(i=2, resident=fields(h["resident"], "ready hits hit_bytes fills"),
                          operators=dict(head=fields(h["operators"]["head"], "sd reads copy rail pi reader wall")),
                          rail=fields(h["rail"], "cache arm join restore")))


def calibrate(timed):
    from planner_build import workload_info
    if identity(SOURCE) != B10:
        raise ValueError("b10 prompt differs from capture producer")
    doc = read(DEV / "description_v8.json")
    base = read(HERE / "v6_decision_inputs.json")
    measured = aggregate(doc, capture(read(timed / FIXED)["fixed"]), capture(read(timed / SEQUENTIAL)))
    # These two service proxies are common to the original b18 and b10 bindings.
    r = capture(read(timed / base["ring"])["baseline"])["phases"][1]["ring"]
    a = capture(read(timed / base["attention"])["serial"])["phases"][2]
    return dict(schema=SCHEMA, workload_info=workload_info(SOURCE), image=doc["image"],
                sources=[FIXED, SEQUENTIAL], shared_proxies=[base["ring"], base["attention"]],
                ring=fields(r, "wait posted bytes publish setup sessions close"),
                attention=dict(resident_attention=fields(a["resident_attention"], "ready hits hit_bytes fills"),
                               operators=dict(attention=fields(a["operators"]["attention"], "sd reads rail pi reader")),
                               rail=fields(a["rail"], "cache arm join restore")), **measured)


def catalog(doc, counts):
    """Expand anonymous timing slots, preserving both SD denominators exactly.

    admit_layer counts nonresident bytes by role. Recover just the number of
    misses of each size. Slot order has no physical meaning. whole_v6.expert
    emits both paths, clears LBAs and binds the requests to live lookup.
    """
    layers = doc["expert_layers"]
    # Aggregate missing bytes identify the two down shapes only because
    # the gate/up footprint and packet count are constant across all layers.
    gate_sizes = {sum(g["roles"][p["role"]]["padded_bytes"]
                      for p in g["packets"] if p["role"] != "down") for g in layers}
    if len(gate_sizes) != 1:
        raise ValueError("mixed gate footprints require separate SD denominators")
    bands, = {len(g["packets"]) for g in layers}
    small, large = sorted({g["payload_bytes"] for g in layers})
    misses, partial = divmod(counts["bypass"], bands)
    big, remainder = divmod(counts["bypass_bytes"]-small*misses, large-small)
    left = {small: misses-big, large: big}
    if partial or remainder or min(left.values()) < 0:
        raise ValueError("inconsistent aggregate expert sizes")
    rows = []
    for layer, g in enumerate(layers):
        for ordinal in range(doc["top_k"]):
            size = g["payload_bytes"]
            miss = left[size] > 0
            left[size] -= miss
            for packet in g["packets"]:
                role = packet["role"]
                matrix = g["roles"][role]
                padded = matrix["padded_bytes"]
                index = ordinal * matrix["bands"] + packet["index"]
                lba = matrix["first_lba"] + index * (padded // doc["sector_bytes"])
                rows.append(dict(id=f"v8.l{layer}.e{ordinal}.{role}.r{packet['row']}", role=role,
                                 offset=(lba-doc["image_lba"])*doc["sector_bytes"], lba=lba,
                                 padded=padded, valid=matrix["valid_bytes"], resident=not miss))
    for hit, name in ((True, "hit"), (False, "bypass")):
        sizes = [r["padded"] for r in rows if r["resident"] == hit]
        if (len(sizes), sum(sizes)) != (counts["hits" if hit else "bypass"], counts[name+"_bytes"]):
            raise ValueError("catalog does not match measured service denominators")
    return rows


def native_jobs(doc, service, cart):
    """Take byte spans only. Embed uses row zero until the guest supplies its token."""
    layout = read(DEV / "whole_compact.json")
    if layout["image"] != doc["image"]:
        raise ValueError("native layout does not match packed image")
    unit = doc["sector_bytes"]
    jobs = []
    for g in layout["groups"]:
        if g["kind"] != "native" or g["bootstrap"]:
            continue
        start = g["file_offset"]
        for off, sector, skip, n, count in cuts(start, g["call_bytes"], unit, cart[1]-cart[0]):
            jobs.append(dict(role=g["role"], layer=g["layer"], file_offset=start+off,
                             file_sector=sector, lba=service["native_lba"]+sector, sectors=count,
                             skip=skip, valid_bytes=n, pi_bytes=unit*count, cart=cart[0]))
    transfer = service["transfer"]
    if sum(j["pi_bytes"] for j in jobs) != transfer["pi_bytes"]-transfer["direct_bytes"]:
        raise ValueError("native counts disagree with observed packed and total bytes")
    return jobs


def _b10(workload, out):
    from planner_build import workload_info
    info = workload_info(workload)
    doc, service = read(DEV / "description_v8.json"), read(SERVICES)
    if (service["schema"] != SCHEMA or service["workload_info"] != info or service["image"] != doc["image"]):
        raise ValueError("aggregate calibration differs from prompt or image")
    base = fields(read(HERE / "v6_decision_inputs.json"), "native_layout placement cart")
    jobs = native_jobs(doc, service, base["cart"]["native"])
    packet = dict(phase=2, expert_demand_unordered=catalog(doc, service["expert"]), **service["timing"])
    target = out.resolve() / "workload-calibration"
    target.mkdir(parents=True, exist_ok=True)

    def emit(name, data):
        path = target / (name + ".json")
        path.write_text(json.dumps(data, separators=(",", ":")) + "\n")
        return str(path)

    def run(phase, index=2):
        return dict(captures=dict(calibration=dict(result=dict(phases=[None]*index + [phase]))))

    native = dict(input=0, jobs=jobs, operator_envelopes=service["native"])
    ring = dict(baseline=run(dict(ring=service["ring"]), 1), rolling=run(dict(input=0, **service["transfer"])))
    base.update(workload_info=info, routes=emit("routes", dict(positions=[])),
                native=emit("native", dict(phases={"2": native})),
                physical=emit("catalog", dict(phases=[None, None, packet])),
                ring=emit("ring", ring), service=emit("head", run(service["head"])),
                attention=emit("attention", dict(serial=run(service["attention"]))),
                scope="Historical aggregate service only. Catalog ordinals are not observations.")
    return workload, Path(emit("binding", base))


class MissingCalibration(LookupError, ValueError):
    """A valid workload has no registered calibration."""


def _default(workload, out):
    return None, None


# Only explicitly registered exact identities can consume their services.
CALIBRATIONS = {B10: _b10}

# Partial services qualify an experiment, never a priced solve.
PARTIAL = ((DEV / "b42-workload.json", DEV / "calibration/b42-ordinary-services.json",
            "b42-ordinary-observed-services-v1"),)


TRANSITIONS = ((DEV / "b42-workload.json", DEV / "calibration/b42-transition-services.json",
                "b42-transition-observed-services-v1"),)


def transition_observations(workload):
    """Return bounded observations for an exact workload, without pricing it."""
    key = identity(workload)
    for source, path, schema in TRANSITIONS:
        if key == identity(source):
            service = read(path)
            if (service["schema"] != schema or service["workload"] != read(source)
                    or not service["independent_idle_verified"]):
                raise ValueError("transition observations differ from the registered workload")
            return service
    return None


def calibration_probe(workload):
    from planner_build import workload_info
    from planner_calibration_probe import select
    key = identity(workload)
    for source, path, schema in PARTIAL:
        if key != identity(source):
            continue
        service = read(path)
        life = read(DEV / "lifecycle-v6.json")
        if service["schema"] != schema or service["workload"] != read(source):
            raise ValueError("partial services differ from registered workload")
        return select(service, workload_info(workload), dict(identity=life["model"], files=life["files"]))
    return None


def resolve(workload: Path | None, out: Path) -> tuple[Path | None, Path | None]:
    if workload is None:
        return None, None
    workload = workload.resolve()
    registry = {default_workload(): _default, **CALIBRATIONS}
    key = identity(workload)
    if key not in registry:
        raise MissingCalibration("no aggregate calibration for this workload")
    return registry[key](workload, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timed", required=True, type=Path)
    parser.add_argument("--calibrate-b10", required=True, type=Path)
    args = parser.parse_args()
    args.calibrate_b10.write_text(json.dumps(calibrate(args.timed), indent=2) + "\n")

# Console · GPT-6 · 01a2c69b-581c-7172-99df-a672a4d220cf
