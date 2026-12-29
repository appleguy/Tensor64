"""Import the measured b18 triplet without manufacturing a Tick job calendar."""
import json
import sys

from .v6_answer_price import REPORT
from .v8_q4_answer_price import compare_serial

# Payload intervals from the pinned guests' linked band_main/extra symbols.
# Each symbol surrounds its payload with two 64-byte guards.
LANDINGS = {
    "serial": (0x802A6F80, 0x8028D500),
    "overlap": (0x802A7480, 0x8028DA00),
}
METER = ("ticks", "read_ticks", "other_ticks", "calls", "sectors", "bytes")


def _layout(name, transport):
    if transport is None:
        return None
    config = transport["layout"]
    start, page, guard = (config[k] for k in ("scratch", "page", "guard"))
    slots = [start + i * page for i in range(2)]
    return dict(
        cart_sdram_page_ranges=[[lo, lo + page] for lo in slots],
        cart_sdram_payload_ranges=[[lo + guard, lo + page - guard] for lo in slots],
        rdram_virtual_payload_ranges=[[lo, lo + 104960] for lo in LANDINGS[name]],
        cart_guard_bytes=guard, rdram_guard_bytes=64,
        provenance="Verified MAP plus linked payload ranges, no per-request landing observations",
    )


def _meter(item):
    return {k: item[k] for k in METER}


def _arm(name, run, transport):
    phases = {key: _meter(run["phases"][key]) for key in REPORT}
    wall = run["total_ticks"]
    unassigned = wall - sum(phase["ticks"] for phase in phases.values())
    read = sum(phase["read_ticks"] for phase in phases.values())
    return dict(
        rom_zhash=run["rom_zhash"], phases=phases,
        decisions=[dict(index=x["i"], id=x["token"], decision=_meter(x["decision"]),
                        piece=_meter(x["piece"])) for x in run["choices"]],
        wall_ticks=wall, unassigned_ticks=unassigned, foreground_read_ticks=read,
        outside_foreground_read_ticks=wall-read,
        known_layout=_layout(name, transport), transport=transport,
        trace=None,
        occupancy_ticks=dict(sd_dat=None, pi_wire=None, useful_cpu=None),
        overlap_ticks=None,
    )


def _contrast(before, after):
    return {key + "_saved": before[key] - after[key] for key in
            ("wall_ticks", "foreground_read_ticks", "outside_foreground_read_ticks",
             "unassigned_ticks")}


def reconcile(whole, serial, serial_idle, overlap, overlap_idle):
    """Validate the real captures and return a separate aggregate evidence plane."""
    score = compare_serial(whole, serial, serial_idle, overlap, overlap_idle)
    staged, scheduled = score["whole_to_serial"], score["whole_to_overlap"]
    arms = dict(
        direct=_arm("direct", staged["stock"], None),
        serial=_arm("serial", staged["whole_band"], score["serial_transport"]),
        overlap=_arm("overlap", scheduled["candidate"], scheduled["transport"]),
    )
    return dict(
        schema="tick-native-receipt-v1", evidence="MEASURED-PHYS", hz=staged["hz"],
        workload=dict(prompt=staged["stock"]["prompt"], predictions=staged["stock"]["ids"],
                      answer_hex=staged["stock"]["answer_hex"], stop="natural"),
        arms=arms,
        contrasts=dict(staging=_contrast(arms["direct"], arms["serial"]),
                       scheduling=_contrast(arms["serial"], arms["overlap"]),
                       combined=_contrast(arms["direct"], arms["overlap"])),
        unknown=["physical per-request issue, status and completion clocks",
                 "PI join/restore and consumer last-use clocks by request",
                 "callback path and destination by request",
                 "SDK internal SD commands and PI pieces"],
        scope="Aggregate physical receipts. Do not interpret phase brackets as event clocks, "
              "rebind untimed synthetic reader events, or price a stream from this evidence alone.",
    )


def main():
    print(json.dumps(reconcile(*json.load(sys.stdin)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
