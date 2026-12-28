"""Regression checks for c128 live attention on the linked V6 body."""
import unittest
from types import SimpleNamespace

from . import v6_live_attention as live
from . import v6_linked_token as linked
from . import v6_window as window
from . import v6_attention_price as price
from .tinybrain_v6 import CAP, TICK_HZ
from .v6_trace import HALF_QK_CYCLES, HALF_AV_CYCLES


class LiveAttention(unittest.TestCase):
    price = dict(qk=HALF_QK_CYCLES, av=HALF_AV_CYCLES, head32=29600, hz=TICK_HZ)
    pi = dict(slope=.91, launch=74, after_length=16, join=38)

    def test_first_prediction_is_prefill(self):
        self.assertEqual(live.live_length(18, 1), 19)
        self.assertEqual(live.live_length(18, 109), 127)
        for p, step in ((0, 1), (18, 0), (18, 110)):
            with self.assertRaises(ValueError):
                live.live_length(p, step)

    def test_original_owners_and_cuts(self):
        for i in range(12):
            for layer in (None, dict(q=432, k=432, v=816, o=432)):
                tr = linked.attention_transport(self.pi, i, layer)
                tasks, manifest, _ = window.attention_program(i, tr, host_qk=True)
                ref = window.attention(i, tr, host_qk=True)
                self.assertEqual(sum(r["size"] for r in manifest), 32*52224)
                self.assertEqual(live.timing(tasks,CAP,{})[0], ref["count"])
                old = live.clocks(self.price, "live_proxy", 128)
                self.assertEqual(live.timing(tasks,CAP,old), live.timing(tasks,CAP,{}))

    def test_reader_preserves_grouped_heads_and_tail(self):
        single = live.clocks(self.price, "fp16", 1)
        self.assertEqual(single["av"], (9216, ("cpu",)))
        self.assertEqual(single["qk"], (9216, ("cpu",)))
        self.assertEqual(live.clocks(self.price, "fp16", 3)["av"][0], 768*(45+24)//2)
        self.assertEqual(live.clocks(self.price, "head32", 32)["qk"][0], 12*29600)
        for n in (1, 17, 32, 128):
            fp = live.clocks(self.price, "fp16", n)
            reuse = live.clocks(self.price, "reuse5", n)
            for name in ("qk", "av"):
                self.assertEqual(fp[name][0]-reuse[name][0], (12-4)*64*n*5//2)
            self.assertEqual(reuse["softmax"], fp["softmax"])

    def test_observed_gate_and_poll_edge(self):
        service = SimpleNamespace(visibility=200, poll=350, post=[520])
        for end in (1, 2000, 3400):
            for last in (100, 1975, 1976, 8210):
                expected = linked.body_window(service,dict(end=end,transfers=[]),
                                              dict(post=520),[last],"nominal")
                charged, wait = live.observed(end,last+200,350,window.IDLE_COUNT,520)
                self.assertEqual(charged, expected)
                self.assertEqual(wait, charged-end-870)

    def test_shorter_reader_can_expose_sd_wait(self):
        arrival = 30000
        slow, slow_wait = live.observed(40000, arrival, 350, window.IDLE_COUNT, 520)
        fast, fast_wait = live.observed(10000, arrival, 350, window.IDLE_COUNT, 520)
        self.assertEqual(slow_wait, 0)
        self.assertGreater(fast_wait, 0)
        self.assertEqual(slow-fast, 30000-fast_wait)


class PhysicalAttention(unittest.TestCase):
    @staticmethod
    def rows():
        for n in price.N:
            for mode in ("lean", "stamped"):
                for i,arm in enumerate(("scalar","grouped","grouped","scalar")):
                    wall = n*(120 if arm=="scalar" else 72)
                    stamp = n if mode=="stamped" else 0
                    yield dict(live=n,mode=mode,rep=i,arm=arm,start=2**32-10,end=wall-10,
                               bad=0,wall=wall,qk=30*stamp,soft=10*stamp,av=20*stamp)

    def setUp(self):
        self.receipt = dict(status="complete",evidence="physical-capture",target="v6-attention",
                            state="v6-attention",rom_zhash=price.ROM,readback_verified=True,
                            sram_before="original",sram_after="original",
                            result=dict(timing_usable=True,cases=list(self.rows()),
                                        brackets=[dict(pre_max=1,post_max=5)]))

    def test_once_per_layer(self):
        p = dict(attention=price.score(self.receipt),hz=TICK_HZ)
        self.assertEqual(p["attention"]["metrics"]["wins"],16)
        for n in range(1,129):
            for mode, factor in (("scalar",120),("grouped",72)):
                graph = live.clocks(p,mode,n)
                self.assertEqual(set(graph),{"qk","softmax","av"})
                self.assertEqual(sum(t for t,_ in graph.values()), max(n,4)*factor)
                self.assertEqual(graph["softmax"],(max(n,4)*factor//6,("cpu",)))

    def test_bad_timing(self):
        with self.assertRaises(ValueError):
            price.score(dict(self.receipt,evidence="offline-replay"))
        self.receipt["result"]["timing_usable"] = False
        with self.assertRaises(ValueError):
            price.score(self.receipt)
        self.receipt["result"]["timing_usable"] = True
        self.receipt["result"]["cases"][7]["wall"] += 5
        with self.assertRaises(ValueError):
            price.score(self.receipt)


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24
