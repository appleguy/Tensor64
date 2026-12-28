"""Cross-arm join and whole-suite cost contracts."""
from unittest import TestCase

from .v6_packet_turn import charge,totals,wait_split,JUDGES
from .v6_runtime_memory import value_phase,dmem
from .v6_prefill_schedule import workspace


class Packet(TestCase):
    def setUp(self):
        self.turns=[dict(id=str(i),prompt=1,generated=i+1,steps=i,reason="eos",
                         prefill_ms=1000.,decode_ms=i,turn_ms=1000.+i,recut_ms=None)
                    for i in range(64)]
        self.prompts={r["id"]:dict(staged=dict(counters=dict(sd_jobs=3,sd_bytes=8192)))
                     for r in self.turns}
        self.admit={r["id"]:dict(prefill_jobs=3,prefill_bytes=8192,prefill_pi_bytes=8192,
                    unseeded_weight_bytes_saved=0,retained_expert=6*46875,unseeded_expert=5*46875,
                    prefill=46875) for r in self.turns}
        self.grade=dict(counts={"prompt":64,"generated":2080,"endings.cap":0},
                        judges={name:dict(n=64,capped=0,complete=i+1) for i,name in enumerate(JUDGES)})

    def test_all_attempts_and_no_duplicate_stop(self):
        t=charge(self.turns,self.prompts,self.admit)
        score=totals(t,self.grade)
        self.assertEqual(t[0]["turn_ms"],1001)
        self.assertEqual(score["step_ms"],1)
        self.assertAlmostEqual(score["suite_s"],(64*1001+2016)/1000)
        self.assertAlmostEqual(score["seconds_per_complete"]["engram"],score["suite_s"]/2)

    def test_unmatched_admission_or_reply(self):
        self.admit["0"]["prefill_jobs"]+=1
        with self.assertRaises(ValueError):
            charge(self.turns,self.prompts,self.admit)
        self.turns[0]["generated"]+=1
        with self.assertRaises(ValueError):
            totals(self.turns,self.grade)

    def test_causal_split_excludes_occupied_observation(self):
        a=dict(start=5,end=8,cause="SD transfer pending",release=25)
        b=dict(start=8,end=12,cause="HEAD visibility delay",release=25)
        self.assertEqual(wait_split(dict(waits=[a,b]))[a["cause"]],3/46875)
        with self.assertRaises(ValueError):
            wait_split(dict(waits=[dict(a,release=6)]))

    def test_release_before_dmem_alias(self):
        for rows in (32,43):
            self.assertEqual(value_phase(workspace(rows))["sp"]["allocated"],2816)
        mem=workspace(43)
        mem["extra"]["act"]=1536*43
        with self.assertRaises(ValueError):
            value_phase(mem)
        with self.assertRaises(ValueError):
            dmem("value",sp_halted=True,dma_idle=True,outputs_retired=False)


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24
