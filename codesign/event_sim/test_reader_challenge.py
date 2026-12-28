"""Small ordered-reader counterexamples. No models or physical timing inputs."""
from dataclasses import replace
import json
from pathlib import Path
import unittest

from . import buffer_reader, buffer_timeline, v8_native_search as search


def tiny(retained):
    # 2 sectors with the last 512 bytes retained at the far end, then the
    # next 2 sectors. Even in the same RAM slot offset 512 differs from 0.
    jobs = [
        dict(request=1, sector=100, sectors=2, rows=2, interior=1,
             edge=None, retained=0),
        dict(request=2, sector=102, sectors=2, rows=2, interior=0,
             edge="within", retained=retained),
    ]
    p = dict(tag_setup=1, sector_set=1, sd_issue=1, sd_wait=4, publish_cache=1,
             fast_arm=1, pi_issue=1, pi_wait=5, fast_restore=1, tag_release=1)
    prices = {2: [dict(charges=dict(fast=p), wall=dict(fast=sum(p.values())))]}
    reader = buffer_reader.materialize({"runs": {"p": {"jobs": jobs}}}, prices,
                                       {"p": {"1": 8, "2": 10}})
    budget = search.Budget((0,), (0,4096), search.PAGE_B, 4096, "tiny")
    return reader, budget


class ReaderChallenge(unittest.TestCase):
    def test_carry_across_offsets_even_on_one_landing(self):
        reader, budget = tiny(512)
        policy = search.Policy(check=1, reserve=1, retained=7)
        program = search.compile_program(reader, budget, search.Variant("within",policy=policy))
        for n in (2,1):
            with self.subTest(landings=n):
                trace = []
                plan = search.Plan(1,n,0,False,issue="demand",pi="demand")
                prices = search.replay(program, plan, trace=trace)
                # Two serial 17-tick commands plus 18 work and one 7-tick copy.
                self.assertEqual(prices[0]["partial"], 2*17 + 18 + 7)
                self.assertEqual(prices[0]["sector_copy_count"], 7)
                self.assertEqual(prices[0]["carry_copies"], 1)
                search.certify(program, plan, prices)
                if n == 1:
                    marks = {op:t for t,op,i,*_ in trace if i==1}
                    self.assertLessEqual(marks["carry_done"],marks["ram_acquire"])

    def test_group_cannot_cross_a_dependency(self):
        reader, budget = tiny(0)
        plan = search.Plan(1,1,0,False)
        program = search.compile_program(reader, budget, search.Variant("within",merge="tails128"))
        trace = []
        prices = search.replay(program, plan, trace=trace)
        self.assertEqual(prices[0]["sd_commands"],1)
        chunk = reader.parts["p"]
        buffer_timeline.verify(trace,chunk,plan,budget,{}, {}, {})
        # Equal bytes and LBAs, but the second address is no longer known.
        split = [chunk[0],replace(chunk[1],boundary=None)]
        with self.assertRaises(ValueError):
            buffer_timeline.verify(trace,split,plan,budget,{}, {}, {})


def accepted_mutations(path):
    """Optional .367 check. Return names of invalid changes that still pass."""
    from benchmarks.n64.tinybrain_answer_integrated import reader_trace as rt
    contract = Path(rt.__file__).with_name("reader_callbacks.json")
    data = Path(path).read_text()
    rt.verify(json.loads(data),contract)
    for mutation in ("drop_interior","drop_terminal","flip_pair","truncate_last","invent_slot"):
        trace = json.loads(data)
        events = trace["runs"]["cold-prompt"]["events"]
        if mutation.startswith("drop"):
            terminal = mutation=="drop_terminal"
            i = next(i for i,e in enumerate(events)
                     if e["event"]=="checkpoint" and e["terminal"]==terminal)
            events.pop(i)
            trace["runs"]["cold-prompt"]["checkpoints"] -= 1
        elif mutation == "flip_pair":
            e = next(e for e in events if e["event"]=="checkpoint")
            e["paired_q4"] = not e["paired_q4"]
        elif mutation == "truncate_last":
            next(e for e in reversed(events) if e["event"]=="band_begin")["rows"] = 1
        elif mutation == "invent_slot":
            for e in events:
                for addr in ("src","dst"):
                    if e.get(addr,{}).get("space")=="band0":
                        e[addr]["space"] = "unallocated"
        for i,e in enumerate(events):
            e["seq"] = i
        try:
            rt.verify(trace,contract)
        except ValueError:
            continue
        yield mutation


if __name__ == "__main__":
    unittest.main()


# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.24.363
