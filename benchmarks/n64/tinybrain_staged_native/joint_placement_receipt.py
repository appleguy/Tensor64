"""TBJP. Stream after the live-slot and joint action decoders."""
import re
import subprocess

try:
    from tinybrain_joint_guest_log import validate_joint
    from tinybrain_live_slots_log import HALF, LAYERS, validate_slots
except ModuleNotFoundError:
    from pathlib import Path
    from runpy import run_path
    folder = Path(__file__).parent
    validate_joint = run_path(str(folder / "joint_receipt.py"))["validate_joint"]
    slots = run_path(str(folder / "live_slots_receipt.py"))
    HALF, LAYERS, validate_slots = slots["HALF"], slots["LAYERS"], slots["validate_slots"]


# Generated from the linked plan by placement_pin(plan_rows(plan)). The
# capture runner streams Python modules and has no file-system plan lookup.
# TBJP 53e6f9ff, diagnostic L4 placement. The 33-slot solve is a separate link.
PLACE_PIN = "74bc413bd2812e03b76e5e881a8b563d8a777196a43c4ed9c1e22f6578079ce2"
PLACE = re.compile(
    r"TBLF,PLACE,l=([0-9]+),s=([0-9]+),rank=([0-9]+),base=([0-9a-f]{8}),"
    r"bytes=([0-9]+),lo=([0-9a-f]{8}),hi=([0-9a-f]{8}),ok=1")


def plan_rows(plan):
    """Render an already admitted Tick placement in layer and local rank order."""
    if (plan["schema"] != "tick-placement-v1" or plan["address_space"] != "cart_pi_absolute"
            or plan["publication"] != "prefill_once_through_stop"):
        raise ValueError("TBJP unsupported placement")
    slots = {s["id"]: s for s in plan["slots"]}
    layers = sorted(plan["layers"], key=lambda x: x["layer"])
    if len(slots) != len(plan["slots"]) or [l["layer"] for l in layers] != list(range(LAYERS)):
        raise ValueError("TBJP duplicate slot or incomplete layer map")
    rows = []
    for layer, spec in enumerate(layers):
        for rank, ident in enumerate(spec["slots"]):
            s = slots.pop(ident, None)
            if not s or s["group"] != ("HALF" if layer in HALF else "Q4"):
                raise ValueError("TBJP absent, repeated or wrong-shape slot")
            base, end = s["payload"]
            if s.get("resident_packets", 28) != _resident_packets(layer, end-base):
                raise ValueError("TBJP packet count disagrees with guarded payload")
            rows.append(f"TBJP,PLACE,l={layer},s={rank},rank={rank},base={base:08x},"
                        f"bytes={end-base},lo={s['guard_before']:08x},hi={s['guard_after']:08x},ok=1")
    if slots or not rows:
        raise ValueError("TBJP unbound or empty slot map")
    return rows


def placement_pin(rows):
    data = ("\n".join(rows)+"\n").encode("ascii")
    return subprocess.check_output(["zhash", "--no-catalog", "-"], input=data,
                                   timeout=60).split()[0].decode("ascii")


def _resident_packets(layer, size):
    # The wire already includes the exact guarded payload length.
    if size == 458752:
        return 16
    if size == (784384 if layer in HALF else 686080):
        return 28
    raise ValueError("TBJP inconsistent shape, alignment or guard addresses")


def _placed_slots(rows, tag, pin, exchange, prompt, tiles, decision_cap):
    # validate_joint has checked every original tag and normalized to TBLF.
    first = next((i for i, s in enumerate(rows) if s.startswith("TBLF,PLACE,")), -1)
    end = next((i for i, s in enumerate(rows) if s.startswith("TBLF,WAVE,")), -1)
    if not 0 < first < end or not rows[first-1].startswith("TBLF,LAND,"):
        raise ValueError(f"{tag} requires PLACE between LAND and WAVE")
    quotas = [0]*LAYERS
    prefix_ranks = [set() for _ in quotas]
    records = []
    occupied = []
    for row in rows[first:end]:
        m = PLACE.fullmatch(row)
        if not m:
            raise ValueError(f"{tag} malformed placement or failed guards")
        layer, slot, rank = map(int, m.groups()[:3])
        base, size, lo, hi = (int(m[4], 16), int(m[5]), int(m[6], 16), int(m[7], 16))
        if (layer >= LAYERS or (records and layer < records[-1]["layer"])
                or slot != quotas[layer] or rank != slot):
            raise ValueError(f"{tag} wrong layer, slot or rank order")
        packets = _resident_packets(layer, size)
        if base % 2048 or lo != base-4 or hi != base+size:
            raise ValueError(f"{tag} inconsistent shape, alignment or guard addresses")
        occupied.append((lo, hi+4))
        quotas[layer] += 1
        records.append(dict(layer=layer, slot=slot, rank=rank, base=base, bytes=size,
                            lo=lo, hi=hi, ok=1))
        if packets == 16:
            prefix_ranks[layer].add(rank)
            records[-1]["resident_packets"] = packets
    if any(prefix_ranks) and (max(quotas) > 4 or len(records) > 48):
        raise ValueError(f"{tag} prefix placement exceeds rank capacity")
    occupied.sort()
    if any(a[1] > b[0] for a, b in zip(occupied, occupied[1:])):
        raise ValueError(f"{tag} overlapping guarded slots")
    # Identical linked placements use the original TBJP canonical row prefix.
    if placement_pin(["TBJP,"+s[5:] for s in rows[first:end]]) != pin:
        raise ValueError(f"{tag} layout differs from the registered placement")
    result = validate_slots(rows[:first]+rows[end:], physical=True, fixed=True, quotas=quotas,
                            exchange=exchange, prompt=prompt, tiles=tiles, decision_cap=decision_cap,
                            prefix_ranks=prefix_ranks if any(prefix_ranks) else ())
    result["placement"] = dict(pin=pin, quotas=quotas, slots=records)
    return result


def validate_placed(lines, *, physical, tag, build, pin=PLACE_PIN, exchange=(), prompt=23, listed=False,
                    head_grants=2, tiles=(), head_early=True, transition=False, decision_cap=None):
    return validate_joint(lines, physical=physical, head_grants=head_grants, tag=tag, build=build, listed=listed,
                          head_early=head_early, transition=transition,
                          decode_slots=lambda rows: _placed_slots(rows, tag, pin, exchange, prompt, tiles, decision_cap))


def validate(lines, *, physical=True):
    return validate_placed(lines, physical=physical, tag="TBJP", build="tbjp29")


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
