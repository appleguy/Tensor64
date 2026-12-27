import unittest
from types import SimpleNamespace

from .cart_regions import PAGE
from .resource_dag import Task
from .smol_buffers import choose, geometry, page_prices, ring_peak, static_issue


class SmolTest(unittest.TestCase):
    def test_no_credit_for_unreserved_bank_or_other_map(self):
        def row(i,n,reserved,cost):
            return dict(map=i, name=f"{i}.{n}", slots=n, bank=100, static_bytes=reserved,
                        ram_bytes=50, raw={"early":dict(ticks=cost,cart_peak=1)})
        rows = [row(0,1,800,30),row(0,2,800,10),row(0,3,800,1),row(1,3,650,11)]
        self.assertEqual(choose(rows,1000,"early","raw")["name"], "0.2")
        self.assertEqual(choose(rows,950,"early","raw")["name"], "1.3")
        with self.assertRaisesRegex(ValueError, "no feasible"):
            choose(rows,800,"early","raw")

    def test_same_refills_and_early_embedding_dependency(self):
        m = dict(original=2,layout=dict(cart_bytes=4*PAGE,sd_bank_bytes=PAGE,streamed_head=True),
                 first=[("a",("x",512,())),("b",("y",512,("x",)))],
                 transfers={"a":dict(size=32,sd_bank_offset=0,refill="x",sd_bank=0),
                            "b":dict(size=32,sd_bank_offset=0,refill="y",sd_bank=1)})
        layout, transfers, batches = geometry(m,1)
        self.assertEqual(layout["cart_bytes"],3*PAGE)
        self.assertEqual(transfers["b"]["sd_bank"],0)
        self.assertEqual(m["transfers"]["b"]["sd_bank"],1)
        self.assertEqual(batches[0].address_after,("embedding.sd",))
        tasks, _ = static_issue([Task("a",1,("pi",)),Task("b",1,("pi",))],batches,1)
        self.assertEqual(tasks[2].depends_on,("x","a"))

    def test_ring_release_and_page_cost(self):
        spans = dict(a=SimpleNamespace(start=5),b=SimpleNamespace(start=8),
                     x=SimpleNamespace(end=8),y=SimpleNamespace(end=12))
        transfers = dict(a=dict(size=16,staging_offset=0,reader="x"),
                         b=dict(size=16,staging_offset=0,reader="y"))
        self.assertEqual(ring_peak(spans,transfers,32),16)
        spans["x"].end = 9
        with self.assertRaisesRegex(ValueError,"before final reader"):
            ring_peak(spans,transfers,32)
        base = [Task("a",100),Task("b",100)]
        adjusted = page_prices(base,transfers,dict(offsets=dict(a=PAGE-16,b=PAGE-8)))
        self.assertEqual([x.ticks for x in adjusted],[100,176])
        self.assertEqual(base[-1].ticks,100)
