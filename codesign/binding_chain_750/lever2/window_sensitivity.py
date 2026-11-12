"""Structural Tick replay of attention Key-head lookahead widths 2,3,4,8.

No source/runtime files outside this lane are modified; monkeypatch only exists
inside this process. The expanded graph assumes existing RSP queue FIFO and
all existing buffer ownerships. Priced-only, 2472 unknown services/token.
"""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import json

from codesign.tick_e2e import attention
from codesign.tick_e2e.predict_generalization import make_prices, check_independent_pi_document
from codesign.tick_e2e.replay import replay
from codesign.tick_e2e.service_catalog import price_graph
from codesign.tick_e2e.spec import Spec
from codesign.tick_e2e.study_unpriced_pricing import price_new_services
from codesign.tick_e2e.test_compiler import supported
from codesign.tick_e2e.token_sequence import compile_sequence

SOURCE = Path(attention.__file__).read_text()
TICKS_PER_MS=46875
OUT = Path(__file__).with_name("WINDOW_PREDICTIONS.json")
OLD_INIT = """    keys[0] = submit_key(0, cpu)
    keys[1] = submit_key(1, keys[0][0])
    cpu = keys[1][0]
"""
OLD_MORE = "        if h + 2 < 8:\n            keys[h + 2] = submit_key(h + 2, cpu)\n            cpu = keys[h + 2][0]\n"


def set_width(width):
    if width not in (2, 3, 4, 8):
        raise ValueError(width)
    if SOURCE.count(OLD_INIT)!=1 or SOURCE.count(OLD_MORE)!=1:
        raise ValueError("Tick attention source drift")
    src = SOURCE.replace(OLD_INIT,
        f"    for initial in range({width}):\n"
        "        keys[initial] = submit_key(initial, cpu)\n"
        "        cpu = keys[initial][0]\n", 1)
    src = src.replace(OLD_MORE,
        f"        if h + {width} < 8:\n"
        f"            keys[h + {width}] = submit_key(h + {width}, cpu)\n"
        f"            cpu = keys[h + {width}][0]\n", 1)
    ns = {"__name__":attention.__name__, "__package__":attention.__package__}
    exec(compile(src,str(attention.__file__),'exec'),ns)
    attention.pipeline=ns["pipeline"]


def main():
    check_independent_pi_document()
    rows=[]
    for width in (2,3,4,8):
        print("BUILD_LOOKAHEAD",width,flush=True)
        set_width(width)
        g = compile_sequence(Spec.from_dict(supported()), 2,
                             first_token=False, expanded_g3=True,
                             cross_token_prefetch=True)
        single = SimpleNamespace(events=tuple(replace(e,id=e.id.split(".",1)[1])
                              for e in g.events if e.id.startswith("t0.")),
                              complete=False,omissions=())
        pricing=price_graph(single,cache_profile="hot-traced",tile_profile="synthetic-cold",
                            unpack_profile="synthetic-cold",wb_profile="dirty-traced",
                            scaled_group_profile="synthetic-resident",numerics_profile="synthetic-warm",
                            dma_profile="pi_idle_lower")
        upper,records,skipped=price_new_services(single,pricing.prices,"upper")
        prices,_=make_prices(g,upper,"dom1_fast_5_4_15_0")
        print("REPLAY_LOOKAHEAD",width,flush=True)
        spans=replay(replace(g,complete=True,omissions=()),{},event_prices=prices)
        ends={x.event_id:x.end for x in spans if x.event_id in
              ("t0.token.bookkeeping_and_sync","t1.token.bookkeeping_and_sync")}
        wall=(ends["t1.token.bookkeeping_and_sync"]-ends["t0.token.bookkeeping_and_sync"])/TICKS_PER_MS
        rows.append(dict(width=width,cadence_ms=round(wall,6),
                         graph_events=len(g.events),new_priced_per_token=len(records),
                         remaining_unpriced_per_token=len(pricing.unpriced)-len(records)))
        print("MEASURED_TICK",width,round(wall,6),flush=True)
    base=rows[0]["cadence_ms"]
    for r in rows:
        r["saving_vs_width2_ms"]=round(base-r["cadence_ms"],6)
    OUT.write_text(json.dumps(dict(schema="t64_lookahead_tick_v1",rows=rows,
       limitation="Priced-only two-token synthetic graph, no real RSPQ saturation, CPU cache-layout, or real trained weight sequence. Not a physical prediction.",
       source="codesign/tick_e2e/attention.py with only matching initial/deferred Key submit topology edits"),indent=2)+"\n")
    print("DONE",OUT,flush=True)


if __name__=="__main__":
    main()
