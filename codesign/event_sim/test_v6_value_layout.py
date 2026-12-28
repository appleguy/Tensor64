"""The full-list adjustment is paid exactly once at prefill."""
from unittest import TestCase
from .v6_value_layout import adjust, group_costs, MS
from .v6_stream_price import PINS


def first():
    terms=dict(checks=32, publish=5084, wrap=700, updates=1152, poll=700,
               work=123, pi=14, idle=0, setup=0)
    group=dict(band=0,first=62,jobs=8,full_head=70,posted=100,end=200,visible=210,observed=220)
    last=dict(band=16,first=70,jobs=1,full_head=71,posted=300,end=400,visible=410,observed=420)
    fill=dict(mode="all",start=62,cursor=71,misses=0,polls=2,drain=0,groups=[group,last],
              jobs=[(i*111,111,512*111*i) for i in range(9)],terms=terms,count=sum(terms.values()))
    turn=dict(first_fill_bytes=9*111*512,first_fill_ms=fill["count"]/MS,
              prefill_ms=800,decode_ms=600,turn_ms=1400,steps=1,generated=2)
    return turn,fill


class Layout(TestCase):
    def test_only_publication_and_contention_replaced(self):
        turn,fill=first()
        updated=adjust(turn,fill,4498)
        self.assertAlmostEqual(updated["first_fill_ms"]*MS,32+700+1152+4498*2)
        self.assertEqual(updated["decode_ms"],turn["decode_ms"])
        self.assertAlmostEqual(updated["turn_ms"]-1400,updated["prefill_ms"]-800)
        self.assertAlmostEqual(updated["replaced_ms"],updated["first_fill_ms"]-turn["first_fill_ms"])
        self.assertEqual(updated["steps"],1)
        self.assertEqual(turn["turn_ms"],1400)
        with self.assertRaises(ValueError):
            adjust(updated,fill,4498)

    def test_refuse_release_or_length_mismatch(self):
        turn,fill=first()
        for wrong in (dict(misses=1),dict(polls=3),dict(drain=100),dict(mode="phase"),
                      dict(jobs=[(0,110,0)]*9),dict(cursor=72),dict(count=42)):
            with self.assertRaises(ValueError):
                adjust(turn,dict(fill,**wrong),4498)
        for k in ("band","first","full_head","jobs","observed"):
            turn,fill=first()
            fill["groups"][1][k]=0
            with self.assertRaises(ValueError):
                adjust(turn,fill,4498)

    def test_need_full_measured_observations(self):
        m=dict(first_complete=4, observed_jobs=32, sd_bytes=1818624,
               group_cost=4498,max_group_cost=4908)
        data=dict(rom_zhash=PINS["v6-head-sd"],hz=46875000,evidence="MEASURED-PHYS",metrics=m)
        self.assertEqual(group_costs(data),(4498,4908))
        for k in ("first_complete","observed_jobs","sd_bytes","max_group_cost"):
            with self.assertRaises(ValueError):
                group_costs(dict(data,metrics=dict(m,**{k:0})))
        with self.assertRaises(ValueError):
            group_costs(dict(data,evidence="SIM-CONDITIONAL"))


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.181
