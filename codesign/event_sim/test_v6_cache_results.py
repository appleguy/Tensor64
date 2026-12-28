"""Fixed small calendars for the cache and display comparison."""
import unittest

from . import v6_cache_results as results


class PairedResults(unittest.TestCase):
    def test_cold_starts_survive_omission(self):
        p = [(0,1),(0,2),(1,1),(1,2),(1,3)]
        a = results.by_prompt(p,[-2,6,-3,5,8])
        self.assertEqual(a["first_per_prompt_ms"],{0:-2,1:-3})
        self.assertEqual(a["omit_prompt_ms"],{0:10/3,1:2})
        self.assertEqual(a["warm_ms"],19/3)
        with self.assertRaises(ValueError):
            results.by_prompt(p[:-1]+[(1,4)],[1]*5)

    def test_one_head_fee_per_position(self):
        head = dict(first_count=125, warm_count=-4500)
        values=results.gains([(0,1),(0,2),(1,1)],dict(positions_ms=[0,0,0]),head)
        self.assertEqual(values, [x*results.MS for x in (-4125,500,-4125)])

    def test_first_and_tail_must_both_fit(self):
        hist=[[i,44275,0,4] for i in range(1,12)]
        rules=[dict(layer=i,predecessor=i-1,terminal_min_count=10000,
                    post_consumer_min_count=22528 if i in (1,5,9) else None)
               for i in range(12)]
        combine=[22500]*12
        a=results.deadlines(hist,combine,rules,4)
        self.assertEqual((a["first_pieces"],a["second_pieces"]),(44,0))
        self.assertEqual(a["min_slack_count"]["second"],-28)
        hist[0][2]=28
        hist[4][1]=9999
        b=results.deadlines(hist,[22528]*12,rules,4)
        self.assertEqual((b["first_pieces"],b["second_pieces"]),(40,8))
        with self.assertRaises(ValueError):
            results.deadlines(hist[:-1],combine,rules,4)

    def test_exit_join_no_second_issue_fee(self):
        nominal=dict(second_pieces=0,mean_ms=1.95,cold_ms=1.95,
                     min_slack_count={"second":-28})
        proof=dict(fallback_ms=-1.95,net_incremental_ms=-600*results.MS,
                   paired_incremental_count=[-500,-700],
                   layers={"1":dict(changed_retries=0,min_last_visible_to_sample_count=100)})
        a=results.exit_join(nominal,proof,[(0,1),(0,2)])
        self.assertAlmostEqual(a["mean_ms"],1.95+600*results.MS)
        self.assertAlmostEqual(a["cold_ms"],1.95+500*results.MS)
        with self.assertRaises(ValueError):
            results.exit_join(dict(nominal,second_pieces=2),proof,[(0,1),(0,2)])

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.20.5 / .22
