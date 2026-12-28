"""Small artificial HVS windows, preserving the original HVP comparison."""
import unittest

from . import haidass_sum_calendar as a
from . import haidass_sum_price as s
from . import haidass_vocab_pipeline_calendar as h
from .test_haidass_sum_price import sample


def score():
    return dict(rom_zhash=s.PIN,target="haidass-vocab-sum",evidence="MEASURED-PHYS",
                hz=a.HZ,**s.summed(sample(),s.PIN))


class SumCalendar(unittest.TestCase):
    def test_previous_fold_overlaps_in_every_arm(self):
        for case in a.controls(score()):
            model = h.profiles(dict(case,arm="p"))
            self.assertTrue(model["p"])
            self.assertEqual(sum(w.fold>0 for w in model["waves"]),8)
            self.assertEqual(model["wall"],case["wall"])

    def test_exclude_wrong_artifact(self):
        data = score()
        data["rom_zhash"] = h.PIN
        with self.assertRaisesRegex(ValueError,"capture"):
            a.controls(data)

    def test_single_direct_splice(self):
        obs=score()
        area=dict(epoch=12000,id=5,entry=500,wall=10500)
        base=5000000
        old=dict(turns=[dict(prompt=27,generated=16,id="b39",
                held=dict(assignments={"5":dict(wall=base)}))],direct=dict(epoch=12000))
        proof=a.direct(old,obs,area)
        self.assertEqual(proof["prior_sample"],22500)
        for case in proof["cases"].values():
            self.assertEqual(case["sample"],12000+case["paid"]+10000)
            self.assertEqual(case["b39"],base+case["paid"]-500)

    def test_prompt_once_and_headers_only(self):
        base=dict(wall=2000,first_decode=500,with_prompt=2100,ttft=900,content=1500)
        delta=dict(main=dict(wall=80),prompt=dict(wall=70))
        result=a.changed(base,delta,dict(wall=100,prompt=60),3,2)
        self.assertEqual(result,dict(wall=1940,first_decode=480,with_prompt=2050,ttft=910,content=1470))

    def test_no_credit_for_a_paid_wire(self):
        c=dict(wall=1000,entry=100,wired=750,sample=50)
        self.assertEqual(a.after_wire(c),100)
        with self.assertRaisesRegex(ValueError,"PI occupancy"):
            a.after_wire(dict(c,wall=899))

    def test_pairing_by_triplet(self):
        groups=[{"p":3,"t":4,"r":5},{"t":6,"r":7,"p":8},{"r":9,"p":10,"t":11}]
        cases=[dict(id=i,arm=s.ORDER[i],modes=dict(main=dict(wall=i*3))) for i in range(3,12)]
        sums=a.profile_summary(cases,groups,"main")
        self.assertEqual(sums["gains"]["pt"],dict(median=-3,pairs=[-3,6,-3]))
        self.assertEqual(sums["gains"]["pr"]["pairs"],[-6,3,3])


if __name__=="__main__":
    unittest.main()

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.268
