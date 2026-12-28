"""Check the local activation-after-reduction candidate against observed leases."""
import json
from pathlib import Path
import sys

trace = json.loads(Path(sys.argv[1]).read_text())
out = []
for case in trace["cases"]:
    if case["arm"] != "d":
        continue
    for tile, successor in zip(case["tiles"],case["tiles"][1:]):
        i = tile["tile"]
        if i % 8 != 7:
            continue
        activation, = (d for d in case["dma"]
                       if d["resource"]=="activation" and d["slab_or_tile"]==(i+1)//8)
        prior_result, = (d for d in case["dma"]
                         if d["resource"]=="output" and d["slab_or_tile"]==i-2)
        full, = (w for w in case["wait_calls"] if w["mask"]==8
                 and tile["launch"] <= w["start"] <= activation["issue"])
        reduce = [(a,b) for a,b,_ in case["cpu_reduce_blocks"]
                  if tile["launch"] <= a < successor["launch"]]
        early, late = reduce[0][0],reduce[-1][1]
        assert prior_result["complete_delivery"] < full["start"] < activation["issue"] < early
        assert tile["act"] != activation["dmem"] == successor["act"]
        assert abs(tile["act"]-activation["dmem"]) >= 528
        assert tile["rsp_exit_ordinal"] < successor["launch_ordinal"]
        spin = full["end"]-full["start"]
        # Permute the observed CPU reduction and non-spinning submit work,
        # keeping both costs but removing the FIFO wait. Charge the observed
        # activation issue-to-delivery duration; report allowance for shifts in
        # control, wrapper costs, and scheduler quantization rather than
        # claiming an observed result for the alternate schedule.
        hypothetical_issue = late-spin
        service_and_visibility = activation["complete_delivery"]-activation["issue"]
        hypothetical_ready = hypothetical_issue+service_and_visibility
        rsp_fence = tile["rsp_exit_delivery"]
        out.append(dict(case=case["id"],shape=case["shape"],predecessor_tile=i,
                        cpu_spin_master_ticks=spin,
                        observed_reduce_interval=[early,late],
                        observed_activation_issue=activation["issue"],
                        observed_activation_delivery=activation["complete_delivery"],
                        rsp_exit_consumable=rsp_fence,successor_launch=successor["launch"],
                        modeled_activation_issue=hypothetical_issue,
                        modeled_activation_ready=hypothetical_ready,
                        extra_overhead_budget_before_rsp_exit=rsp_fence-hypothetical_ready,
                        extra_overhead_budget_before_successor=successor["launch"]-hypothetical_ready,
                        rsp_to_next_launch_existing=successor["launch"]-rsp_fence))
print(json.dumps(dict(evidence="lease-checked local permutation of emulator trace",
                      units="Ares master ticks, divide by 4 for model Count",
                      assumption="CPU wrapper, SP service and CPU delivery delays remain near observation",
                      proposed_order="weight next, output prior, reduce joined i-2, then activation, then existing halt+DMA join",
                      rows=out),indent=2))
