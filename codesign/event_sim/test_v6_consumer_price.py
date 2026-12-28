"""One physical wall per case, no double counting SP work and CPU waits."""
import unittest
from . import v6_consumer_price as consumer


class TestConsumer(unittest.TestCase):
    @staticmethod
    def receipt():
        cases, prep = [], {}
        for name,n in consumer.TILES.items():
            prep[name] = dict(repack=99,act=13,setup=11)
            for i,arm in enumerate("lssl"):
                idx = len(cases)
                stamps = [dict(id=idx,tile=t,lo=1,hi=6,**{k:2 for k in consumer.PARTS})
                          for t in range(n)] if arm=="s" else []
                cases.append(dict(id=idx,shape=name,arm=arm,tiles=n,wall=1000+i,
                                  act=7,drain=9,stamps=stamps,out=n*64,**{"in":n*1152}))
        return dict(status="complete",evidence="physical-capture",target="v6-consumer",
                    state="v6-consumer",rom_zhash=consumer.ROM,readback_verified=True,
                    sram_before="same",sram_after="same",
                    result=dict(terminal="V6C,END,cases=16,errors=0",cases=cases,
                                preparation=prep,timing_usable=True))

    def test_partition(self):
        price = consumer.score(self.receipt())
        self.assertEqual(price["costs"]["dn6"],1001.5)
        self.assertEqual(price["costs"]["dn6_act"],13)
        for shape,n in consumer.TILES.items():
            stage = price["cases"][shape]["stamped_mean"]
            self.assertEqual(stage["execution_hi"],6*n)
            self.assertEqual(stage["other"]+n*10+16,stage["wall"])

    def test_evidence(self):
        r = self.receipt()
        with self.assertRaises(ValueError):
            consumer.score(dict(r,evidence="offline-replay"))
        r["result"]["cases"][1]["stamps"][0]["hi"] += 1
        with self.assertRaises(ValueError):
            consumer.score(r)


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24
