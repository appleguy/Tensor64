"""Conditional SiLU/down-prep sensitivity for the verified Image C B6/B5 fixture."""

import argparse
import json
from itertools import accumulate
from pathlib import Path
from statistics import median

from .image_c_sd import EXPERT_BANDS, _head_index, _price_pi

HYBRID_SECTORS = (102, 256, 256, 256, 256, 256, 256, 256, 256, 230, 68)
GATE_AFTER = (15, 43)
IDLE_COUNT = 2344


def replay(case, gate_count, *, second_gate_count=None, lookahead=True,
           publication_feedback=True, final_publication_floor=None, bridge=False,
           mid_probe_cost=None):
    """Price legal host actions against observed HEAD stamps as visibility proxies."""
    ends = tuple(accumulate(n * 512 for n in HYBRID_SECTORS))
    fences = tuple(_head_index(cut, ends) + 1 for cut in accumulate(EXPERT_BANDS))
    consumers = case["consumer_spans"]
    publications = case["publications"]
    observed_proxy = case["observed_ticks"].copy()
    gate_counts = (gate_count, gate_count if second_gate_count is None else second_gate_count)
    if ([r["band"] for r in consumers] != list(range(56))
            or [r["jobs"] for r in publications] != [11, 6, 5]
            or len(observed_proxy) != 22 or min(gate_counts) < 0):
        raise ValueError("expected verified two-expert single-slice case and nonnegative gate cost")
    if final_publication_floor is not None and final_publication_floor < 0:
        raise ValueError("final publication floor must be nonnegative")
    if mid_probe_cost is not None and mid_probe_cost < 0:
        raise ValueError("mid-band probe cost must be nonnegative")
    parts = [[] for _ in consumers]
    nested = []
    for r in case["transfers"]:
        carried = "nested_band" in r
        if carried:
            nested.append(r)
        duration = _price_pi(r["bytes"]) if carried else r["end"] - r["start"]
        parts[r["index"]].append((r["part"], duration, r["bytes"]))
    if (sum(map(len, parts)) != 74
            or any([p for p, _, _ in band] != list(range(len(band))) for band in parts)
            or tuple(sum(size for _, _, size in band) for band in parts) != EXPERT_BANDS * 2):
        raise ValueError("expected two complete 37-transfer expert extents")
    launch = round(median(r["launch_hi"] - r["launch_lo"] for r in nested))
    ack = round(median(r["end"] - r["join_lo"] for r in nested))
    read = round(case["observe_count"] / case["polls"])
    now = publications[0]["end"]
    sent, head, offset = 11, 0, 0
    heads, prefixes, gates, batches, starts = [], [], [], [], []
    polls = empties = idle_polls = 0
    carried = False
    final_release = {"eligible": None, "last_deferred": None, "test": None,
                     "unpublished_idle_count": 0}
    mid_probe = None

    def poll():
        nonlocal now, head, polls, empties
        if head == sent:
            return
        sample = now + read // 2
        now += read
        polls += 1
        before = head
        while head < sent and observed_proxy[head] <= sample:
            head += 1
            heads.append(now)
        empties += int(head == before)

    def publish_b(index):
        nonlocal now, sent
        if sent == 11 and head >= 9 and offset >= 1382 * 512:
            now += publications[1]["count"]
            batches.append(now)
            # B can wait behind A service. The observed A terminal HEAD
            # supplies a proxy boundary, and B media is otherwise fixed.
            delay = max(0, now - observed_proxy[10]) if publication_feedback else 0
            observed_proxy[11:] = [t + delay for t in observed_proxy[11:]]
            sent += 6
        if sent == 17 and offset >= ends[-1]:
            if final_publication_floor is not None:
                attempt = {"band": index, "tick": now}
                if final_release["eligible"] is None:
                    final_release["eligible"] = attempt
                if now < final_publication_floor:
                    final_release["last_deferred"] = attempt
                    return
                final_release["test"] = attempt
            now += publications[2]["count"]
            batches.append(now)
            # A late second publication can exhaust the first B batch.
            delay = max(0, now - observed_proxy[16]) if publication_feedback else 0
            observed_proxy[17:] = [t + delay for t in observed_proxy[17:]]
            sent += 5

    for index, consumer in enumerate(consumers):
        expert, band = divmod(index, len(EXPERT_BANDS))
        fence = expert * 11 + fences[band]
        publish_b(index)
        while head < fence:
            if head == sent:
                if (final_publication_floor is None or sent != 17
                        or now >= final_publication_floor):
                    raise ValueError("current band requires an unpublished descriptor")
                delay = min(IDLE_COUNT, final_publication_floor - now)
                now += delay
                final_release["unpublished_idle_count"] += delay
                publish_b(index)
                continue
            now += IDLE_COUNT
            idle_polls += 1
            poll()
            publish_b(index)
        for part, duration, size in parts[index][int(carried):]:
            now += duration
            if expert == 0:
                offset += size
            poll()
            if part + 1 < len(parts[index]):
                publish_b(index)
        cross_expert = (bridge and expert == 0 and band + 1 == len(fences)
                        and offset == ends[-1] and head >= 11 + fences[0])
        carried = cross_expert or (lookahead and band + 1 < len(fences)
                                   and head >= expert * 11 + fences[band + 1])
        if carried:
            prefixes.append(index + 1)
            now += launch
            pi_done = now + parts[index + 1][0][1]
        starts.append(now)
        remaining = consumer["count"]
        if mid_probe_cost is not None and index == 33 and not carried and head < 15 <= sent:
            elapsed = remaining // 4
            remaining -= elapsed
            now += elapsed
            probe_start = now
            old_head = head
            now += mid_probe_cost
            poll()
            carried = head >= 15
            mid_probe = dict(start=probe_start, end=now, old_head=old_head, head=head,
                             launched=carried)
            if carried:
                prefixes.append(index + 1)
                now += launch
                pi_done = now + parts[index + 1][0][1]
        now += remaining
        if carried:
            now = max(now, pi_done) + ack
            if expert == 0 and not cross_expert:
                offset += parts[index + 1][0][2]
        poll()
        if index in GATE_AFTER:
            duration = gate_counts[expert]
            gates.append((now, now + duration))
            now += duration
    result = dict(wall=now, heads=heads, prefixes=prefixes, gates=gates, publications=batches,
                  polls=polls, empty_polls=empties, idle_polls=idle_polls,
                  first_down_consume=[starts[i + 1] for i in GATE_AFTER])
    if final_publication_floor is not None:
        result["final_release"] = final_release
    if mid_probe_cost is not None:
        result["mid_probe"] = mid_probe
    return result


def compare(payload, costs):
    """Return modeled changes and an absolute wall anchored to each physical case."""
    if (payload.get("timing_usable") is not True or tuple(payload["sectors_per_descriptor"]) != HYBRID_SECTORS
            or [r["offset"] for r in payload["files"]] != [2448, 4896]):
        raise ValueError("expected verified .132 selected-window receipt")
    result = []
    for case in (r for r in payload["cases"] if r["policy"] == "single"):
        baseline = replay(case, 0)
        scenarios = []
        for cost in costs:
            modeled = replay(case, cost)
            delta = modeled["wall"] - baseline["wall"]
            scenarios.append(dict(gate_count=cost, wall_delta=delta, anchored_wall=case["total_count"] + delta,
                                  head_a_delta=modeled["heads"][10] - baseline["heads"][10],
                                  head_b_delta=modeled["heads"][21] - baseline["heads"][21],
                                  added_prefixes=sorted(set(modeled["prefixes"]) - set(baseline["prefixes"])),
                                  lost_prefixes=sorted(set(baseline["prefixes"]) - set(modeled["prefixes"])),
                                  result=modeled))
        result.append(dict(case=case["case"], actual_wall=case["total_count"],
                           actual_prefixes=case["launch_ids"], baseline=baseline, scenarios=scenarios))
    if len(result) != 2:
        raise ValueError("expected two measured single-slice repeats")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--gate-count", type=int, nargs="+", default=(44000, 65000, 100000))
    args = parser.parse_args()
    print(json.dumps(compare(json.loads(args.receipt.read_text()), args.gate_count), indent=2))


if __name__ == "__main__":
    main()
