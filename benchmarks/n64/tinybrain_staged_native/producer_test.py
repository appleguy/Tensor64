"""Verify emitted C causality and compare admitted actions against Tick."""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from codesign.tick_e2e.inventory import Quantity
from producer_compile import (catalog, checked_action, choose, compile_tie, fanout,
                              render_manifest, render_policy, summary)

HERE = Path(__file__).resolve().parent


def sim_prices(receipt):
    table = {}
    for arm in ("seed", "varying"):
        plan = receipt[arm]["plan"]
        for t in plan["transfers"]:
            key = t["band"]["id"]
            events = t["events"]
            ids = {"sd": events.get("sd_issue"), "pi": events["pi_issue"],
                   "join": events["pi_join"], "project": t["consumers"][0]}
            for op, event in ids.items():
                if event is not None:
                    table[key, op] = Quantity(**plan["event_prices"][event])
    return lambda op, record, consumer: table[record.band.id, op]


def compare(receipt, gates, prefer_hit):
    first, live = receipt["routes"]
    revised = {live["position"]: (11, 13, 20, 23)}
    first_routes, live_routes = ({r["position"]: r["ids"]} for r in (first, live))
    price = sim_prices(receipt)
    seed_expert = choose(fanout(first_routes), 24, prefer_hit)
    seed, _ = checked_action(gates[1, seed_expert], first_routes, tag="seed", price_feed=price)
    carry, = seed.next_carry
    results = {}
    for tag, route in (("observed", live_routes), ("changed", revised)):
        fan = fanout(route)
        target = choose(fan, carry.band.expert, prefer_hit)
        eligible = [expert for expert, n in enumerate(fan) if n == max(fan)
                    and expert in (2, 11)]
        alternatives = {}
        for expert in eligible:
            plan, _ = checked_action(gates[1, expert], route, tag=f"{tag}{expert}",
                                     carry=seed.next_carry, price_feed=price)
            alternatives[expert] = summary(plan)
        best = min(alternatives, key=lambda e: (alternatives[e]["ticks"],
                                               alternatives[e]["sd_bytes"], e))
        assert target == best and alternatives[target]["optimal"]
        results[tag] = {"chosen": target, "oracle": best, "alternatives": alternatives}
    assert seed_expert == 2
    assert results["observed"]["chosen"] == 2
    assert results["changed"]["chosen"] == 11
    assert results["observed"]["alternatives"][2]["mode"] == "cart_hit"
    assert results["changed"]["alternatives"][11]["evicts"]
    return {"seed": summary(seed), **results}


C_TEST = r"""
#include <assert.h>
#include "producer_policy.inc"
#include "producer_manifest.inc"

int main(void)
{
    unsigned first[24] = {[20]=1, [2]=1, [23]=1, [13]=1};
    unsigned original[24] = {[11]=1, [4]=1, [6]=1, [2]=1};
    unsigned changed[24] = {[11]=1, [13]=1, [20]=1, [23]=1};
    unsigned empty[24] = {0};
    unsigned retained = lr_policy_choose(first, 24);
    assert(retained == 2 && producer_gate_lba[1][retained] == 16229772u);
    assert(lr_policy_choose(original, retained) == 2);
    unsigned replacement = lr_policy_choose(changed, retained);
    assert(replacement == 11 && producer_gate_lba[1][replacement] == 16233804u);
    assert(lr_policy_choose(first, 24) == retained);
    assert(lr_policy_choose(original, 24) == 2);
    original[11] += 1;
    assert(lr_policy_choose(original, retained) == 11);
    assert(lr_policy_choose(empty, retained) == 24);
    return 0;
}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sim_wave", type=Path)
    args = parser.parse_args()
    gates = catalog()
    prefer_hit, _ = compile_tie(gates)
    assert (HERE / "producer_policy.inc").read_text() == render_policy(prefer_hit)
    assert (HERE / "producer_manifest.inc").read_text() == render_manifest(gates)
    with TemporaryDirectory(prefix="producer-check-", dir=HERE) as work:
        binary = Path(work) / "check"
        subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-I", str(HERE),
                        "-x", "c", "-", "-o", str(binary)], input=C_TEST, text=True, check=True)
        subprocess.run([str(binary)], check=True)
    result = compare(json.loads(args.sim_wave.read_text()), gates, prefer_hit)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

# Author · packed-executor · Codex GPT-6.2 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
