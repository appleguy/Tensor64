"""Select two observable transitions from aggregate serial evidence.

The observations identify exposed service and adjacent work, never their
overlap. Tick ordinals below establish legal action order only. No solver
duration, rank, decoded token or prior issue stream is a calibration price.
"""
from dataclasses import dataclass

from codesign.tick_e2e import joint_residency as jr, whole_policy
from codesign.tick_e2e.inventory import Quantity
from codesign.tick_e2e.joint_ring import Ring

import description_v8
import joint_ring_v8
import joint_v8 as wave


LABEL = "unpriced overlap calibration"


@dataclass(frozen=True)
class Probe:
    workload_info: dict
    evidence: dict


def select(service, info, expected_model):
    """An observed serial bottleneck makes the transition worth sampling."""
    if (service["scope"] != "aggregate serial observations" or
            service["prompt_id"] != info["prompt_id"] or service["model"] != expected_model or
            not service["independent_idle_verified"] or not service["rom"]):
        raise ValueError("serial observations differ from workload or deployment")
    phase, = (p for p in service["phases"] if p["phase"] == 2)
    q = service["queue"]
    miss = phase["expert_bypass"]
    gate, head = (phase["operators"][role] for role in ("gate", "head"))
    if (q["observed_peak"] != 1 or q["pi_pending"] or q["cart_page_capacity"] < 2 or
            not miss or miss["sd_calls"] < 2 or head["reads"] < 2 or head["sd"] or
            min(miss["sd_ticks"], gate["outside_reader"], head["pi"], head["outside_reader"]) <= 0):
        raise ValueError("no paired serial SD and resident PI opportunities for calibration")
    evidence = dict(phase=phase["phase"], source_rom=service["rom"], image=expected_model["identity"],
                    hz=service["hz"], queue=q, unknown=service["unknown"], priced=False,
                    serial_ticks=dict(bypass_sd=miss["sd_ticks"], gate_outside=gate["outside_reader"],
                                      head_pi=head["pi"], head_outside=head["outside_reader"]),
                    reason="Positive serial bypass SD wait and resident head PI alongside outside-reader work. "
                           "Sample the first adjacent pair of each to measure exposure through final release.")
    return Probe(info, evidence)


def _pair(bands, layout, windows, *, carry=(), ring=None):
    edge = Quantity(1, "cp0_tick", "ordering", "one ordinal per probe dependency")
    requests = tuple(jr.Request(b.id, b, "route", (b.id+".use",), edge, edge, edge) for b in bands)
    model = wave.workload("probe."+bands[0].id, requests, {r.consumers[0]:edge for r in requests}, {})
    eligible = frozenset((bands[1].id,)) if carry else frozenset()
    grants = dict(cart=wave.grant(windows), rdram=wave.grant(layout))
    policy = jr.Policy(mode="fixed", keep=tuple(("cart", c.band.id) for c in carry))
    bound = wave.Wave(model, requests, grants, carry, policy, eligible,
                      {r.id:edge for r in requests}, ring=ring)
    return whole_policy.solve_wave(bound)[1]


def lower(probe, info, doc, layout, pages, groups, waves):
    """Replace just two packet prefixes. Full policy and SDK readers check the splice."""
    if (probe.workload_info != info or probe.evidence["image"] != doc["image"] or
            probe.evidence["queue"]["cart_page_capacity"] != len(pages)):
        raise ValueError("probe workload, model or active credit envelope changed")
    # Image C LIST ABI (joint_ring_v8.check_cart). page_spans checks the
    # deployed pages and exclusions before admitting the complete program.
    ring = Ring(joint_ring_v8.DEDICATED, (0x1fff0800,0x1fff0c00), stride=16, guard=4,
                depth=2, setup=1, poll=1, shutdown=1, shared_penalty=0, independent=True,
                managed=True, close=False, split_pi=True)
    for group in groups:
        if group["role"] == "bypass":
            layer = doc["expert_layers"][group["layer"]]
            pair = layer["packets"][:2]
            if [p["role"] for p in pair] != ["gate","up"]:
                raise ValueError("unsupported expert transition")
            # Shape only. The emitted LBA remains unbound until live routing.
            bands = [description_v8.matrix_band(doc, layer["roles"][p["role"]], layer["layer"],
                        p["role"], 0, p["index"], group["id"]+"."+p["role"]) for p in pair]
            size = max(b.sd_bytes for b in bands)
            rows = _pair(bands, layout[:1], [(a,a+size) for a in pages], ring=ring)
            if [r[1] for r in rows[:2]] != ["SD_ISSUE","SD_ISSUE"]:
                raise ValueError("selected rolling calibration did not post the successor")
            group["actions"][:len(rows)] = rows

    head, = (g for g in groups if g["role"] == "head")
    wave_head, = (w for w in waves if w["role"] == "head")
    pair = head["requests"][:2]
    bands = [jr.Band("head"+str(i), doc["image"], 0, None, "head", p["row"],
                     (p["lba"]-doc["image_lba"])*doc["sector_bytes"], p["lba"],
                     p["sectors"], p["pi_bytes"], p["valid_bytes"]) for i,p in enumerate(pair)]
    carry = tuple(jr.Resident("cart", b, p["cart"], "fill."+b.id, "prefill.complete")
                  for b,p in zip(bands,pair,strict=True))
    rows = _pair(bands, layout, [(pair[0]["cart"],pair[1]["cart"]+bands[1].sd_bytes)], carry=carry)
    if rows[2] != [1,"PI_ISSUE",0,1]:
        raise ValueError("resident calibration requires an independent successor landing")
    head["actions"][:len(rows)] = rows
    wave_head["actions"] = head["actions"]
    pair[1]["ram"] = layout[1][0]


# Author · active_runtime · Codex GPT-6 · session ID unavailable
