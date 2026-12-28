"""Small synthetic checks for the phase-bound 16K retention intervention."""
import unittest
from types import SimpleNamespace

from . import v6_pyra_phase as phase


class Phase(unittest.TestCase):
    def test_protected_layout_and_whole_prefixes(self):
        starts = phase.early.p.v6c.slots("stable213")[1]
        entries = [(*divmod(i,24),a) for i,a in enumerate(starts)]
        arena = dict(fixed_starts=entries[:69],lazy_starts=entries[69:],gap_slots=[],
                     table=[0x100000,0x143b120],gap=[0x1440000,0x1900000])
        targets = []
        for i in range(38):
            layer, key = divmod(i,24)
            short = phase.early.DOWNS[layer]==288
            n = (564 if short else 750) - 256*(i==37)
            depth = (2 if short else 3) if i==37 else 4
            targets.append(dict(layer=layer,key=key,jobs=2 if i==37 else 3,sectors=n,
                                depth=depth,start=0xae0000+i*3*131072))
        archived = dict(natural38=[],natural113=targets)
        config = phase.geometry(arena,archived)
        self.assertEqual(config["table"],[0x100000,0xad89c0])
        self.assertEqual(config["gap"],[0xae0000,0x1900000])
        self.assertEqual(sum(h["jobs"] for h in config["gap_slots"]),113)
        self.assertEqual(arena["gap"][0],0x1440000)
        owners = phase.early.allocation(config)
        valid = phase.early.initial(owners,dict(seeded=[[0,1,4]]))
        self.assertEqual(valid[0,0], (starts[0],))
        self.assertEqual(len(valid[0,1]),4)
        self.assertEqual(valid[0,1][0],0xae0000+3*131072)
        targets[-1]["jobs"] += 1
        with self.assertRaises(ValueError):
            phase.geometry(arena,archived)

    def test_exclusions_include_unconsumed_prediction_once(self):
        seq = [SimpleNamespace(input_id=4,n_input=2,next_id=16384),
               SimpleNamespace(input_id=16384,n_input=1,next_id=28001)]
        ids = phase.id_counts({"a":[20000,4]},{"a":seq})
        self.assertEqual((ids["prompt_outside"],ids["decode_outside"],
                          ids["predicted_outside"],ids["turns_outside"]),(1,1,2,1))
        with self.assertRaises(ValueError):
            phase.id_counts({"a":[20000,3]},{"a":seq})

    def test_no_first_readout_fill_credit(self):
        for label, fill in ((phase.POLICY,dict(count=0,jobs=[1])),
                            (phase.POLICY,dict(count=1,jobs=[])),
                            (phase.POLICY.split("__")[0],dict(count=0,jobs=[]))):
            entry = dict(decoded=dict(first_fills={"a":fill},hint_policy=label))
            with self.assertRaisesRegex(ValueError,"phase-matched"):
                phase.price_turns({},entry,"resident1",{},None,None)

    def test_first_output_and_incremental_lengths(self):
        t = dict(steps=2,generated=3,prompt=125,prefill_ms=3000,decode_ms=4000,turn_ms=7000)
        head = dict(count=500*phase.MS,stats=dict(setup=0,resident_claim=2*phase.MS,
                                                 workload="strips"))
        old = dict(head,count=1000*phase.MS)
        shorter = phase.signed.replace_turn(t,old,head)
        self.assertEqual(shorter["turn_ms"],5500)
        self.assertEqual(shorter["prefill_ms"],2500)
        self.assertEqual(shorter["decode_ms"],3000)
        stats = phase.summary([shorter])
        cross = phase.switching(phase.summary([t]),stats,[shorter],head)
        self.assertEqual(cross["extra_outputs_per_turn"],1)
        self.assertEqual(cross["over_128_at_proportional"],1)
        self.assertAlmostEqual(cross["input_proxy_ms"],1998/125)
        with self.assertRaises(ValueError):
            phase.switching(stats,dict(stats,prompt=124),[shorter],head)

    def test_volume_and_request_fees(self):
        # One prompt, two decode positions. Three disjoint 1,680 B tiles
        # for each embedding. Admission changes the fragment count only.
        donor = "resident1"
        c = dict(sd_bytes=10,sd_jobs=1,pi_bytes=170,pi_reads=10,head_pi_bytes=150)
        pf = dict(turns={"full":{donor:{"a":{"staged":{"counters":c}}}}},
                  head={"stats":{"requests":3}})
        fee = {"a":{"prefill_pi_delta":2}}
        head = {"stats":{"requests":2,"pi_bytes":100}}
        arm = dict(rows=[None,None],means=dict(body_bytes=2,pi_bytes=3,body_requests=4))
        total = dict(early_all=3,demand=7,early_jobs=2,cold_jobs=4,pieces=9)
        from unittest.mock import patch
        with patch.object(phase.score,"facts",return_value=(arm,None,None)):
            v = phase.traffic(pf,donor,{"total":total},fee,head)
        self.assertEqual(v["prefill"]["pi_reads"],11)
        self.assertEqual(v["total"]["pi_reads"],11+9+2*(4+3+2))
        self.assertEqual(v["total"]["pi_bytes"],120+2*(2+3+5040+100))
        self.assertEqual(v["total"]["sd_bytes"],10+10*512)


if __name__=="__main__":
    unittest.main()


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.170
