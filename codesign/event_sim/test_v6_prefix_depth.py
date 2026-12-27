"""Synthetic cases for the short-list release and the causal post-input policy."""
from dataclasses import replace
from itertools import product
import unittest

from . import v6_prefix_depth as d
from .test_v6_search_adapter import model


class PrefixDepthTest(unittest.TestCase):
    def setUp(self):
        self.model = model()
        self.profile = self.model.services["resident1"]
        self.price = d.Price(self.profile)

    def test_all_old_vectors_and_mapping(self):
        for depth in range(3):
            pages = d.SLOTS[:depth]
            self.assertEqual(d.bands(pages), d.s.fragments(depth*d.PAGE,pages or 0,d.SCRATCH))
        for v in product(range(3),repeat=4):
            hot = [(n*d.PAGE,pages or 0) for n,pages in zip(v,d.bases(v))]
            old = d.s.replay(self.profile,hot,d.SCRATCH)
            run = d.simulate(self.profile,v)
            self.assertEqual(old["count"]["wall"],run["ticks"])
            self.assertEqual(old["launches"],run["launches"])
            for first in (0,35,63):
                self.assertEqual(self.price(v,first),self.price.legacy(sum(n*3**r for r,n in enumerate(v)),first))

    def test_physical_pages_and_fences(self):
        pages = d.SLOTS[-1:-8:-2]
        pieces = [p for row in d.bands(pages) for p in row]
        offset = 0
        for address,size,fence in pieces:
            page,within = divmod(offset,d.PI_PAGE_BYTES)
            self.assertLessEqual(within+size,d.PI_PAGE_BYTES)
            if page<4:
                self.assertEqual((address,fence),(pages[page]+within,0))
            else:
                self.assertEqual(address,d.SCRATCH+offset)
                end = (offset+size)//d.SECTOR
                self.assertGreaterEqual(4*d.PAGE+sum(d.K144[:fence]),end)
                self.assertLess(4*d.PAGE+sum(d.K144[:fence-1]),end)
            offset += size
        self.assertEqual(offset,d.BUNDLE*d.SECTOR)
        for invalid in ([d.SCRATCH],[0x3800000],[pages[0]+1],d.SLOTS[:5]):
            with self.assertRaises(ValueError):
                d.bands(invalid)
        with self.assertRaises(ValueError):
            d.simulate(self.profile,(4,4,0,0),slots=[pages,pages,[],[]])

    def test_observed_short_list_and_contiguous_join(self):
        for a,b in product((2,3,4),repeat=2):
            v = (a,b,0,0)
            row = d.simulate(self.profile,v,detail=True)
            joined = [0]*4
            seen = sent = idle = 0
            for e in row["events"]:
                if e["kind"]=="sd":
                    continue
                if e["kind"]=="pi":
                    self.assertGreaterEqual(seen,e["required"])
                    self.assertGreaterEqual(e["lo"],idle)
                    joined[e["band"]//d.BANDS] += e["size"]//d.SECTOR
                    idle = e["joined"]
                if e["kind"]=="head":
                    self.assertGreaterEqual(e["lo"],idle)
                    seen = e["after"]
                if e["kind"]=="post":
                    self.assertGreaterEqual(e["lo"],idle)
                    self.assertEqual((e["head"],e["first"]),(seen,sent))
                    rank = e["rank"]
                    if rank:
                        self.assertEqual(e["ack"],joined[rank-1])
                        self.assertLessEqual(e["end"],e["ack"])
                        if e["end"]==1424 and rank<=2:
                            self.assertEqual(sent,seen)
                        if e["end"]==2448:
                            self.assertEqual(e["ack"],2448)
                    sent += e["jobs"]
            self.assertEqual((sent,seen),(40-a-b,40-a-b))
            self.assertEqual(joined,[2448]*4)
            self.assertEqual([p[1] for p in row["posts"]],[10-a,6-b,4,6,4,6,4])
            self.assertEqual(row["ticks"],sum(row["totals"].values()))

    def test_wrap_replays_the_actual_split(self):
        v = (4,3,1,0)
        for first in range(64):
            row,wrapped = self.price(v,first)
            split = next((j for j,(index,n,*_) in enumerate(row["posts"])
                          if (first+index)%64+n>64),-1)
            self.assertEqual(wrapped,split>=0)
            self.assertEqual(row["ticks"],d.simulate(self.profile,v,split=split)["ticks"])

    def test_causal_order_does_not_see_current_rank_or_next_token(self):
        seq = self.model.prompts[0]
        tables = d.Tables(self.model.prompts[1:],[[6,5,4,3]]*4)
        original = next(tables.causal(seq))
        layers = list(seq[1].layers)
        layers[4:] = self.model.prompts[2][1].layers[4:]
        altered = next(tables.causal([seq[0],replace(seq[1],next_id=55,layers=layers)]))
        self.assertEqual(original[:5],altered[:5])
        warm = [2,1,0,0]*6
        for cap in (2,3,4):
            requests,depth,_ = d.slate(original[4],warm,cap)
            self.assertEqual(len(set(requests)),8)
            self.assertEqual(sum(depth),sum(warm)+8)
            self.assertLessEqual(max(depth),cap)
            for key,page in requests:
                self.assertEqual(page,warm[key]+sum(k==key and p<page for k,p in requests))


if __name__=="__main__":
    unittest.main()
