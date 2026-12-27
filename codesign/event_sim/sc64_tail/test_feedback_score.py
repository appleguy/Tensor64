"""Offline controller pricing, with synthetic legal polls and missed probes."""
import unittest

from .feedback_score import BLOCKS, PATTERNS, OBSERVE, GATES, score


def examples():
    cases = []
    priors = {m: {"p": {str(n): [260000*(j+1) for j in range(n)]
                        for n in (7,8)}} for m in "cj"}
    for block, policy in enumerate(BLOCKS):
        for i, pattern in enumerate(PATTERNS):
            n = 7 if policy == "ready4" and 1 <= i <= 4 else 8
            ready = 7 if pattern == "j" else n
            clean = i-1 if n == 7 else 0
            miss = n-ready
            first = OBSERVE+30
            final = first+100+miss*3000
            rows = [dict(dat_ns=5, gap_ns=1, endpoint_count=[j*260000+100, j*260000+110])
                    for j in range(1,n+1)]
            cases.append(dict(
                case=f"w{len(cases):02d}", first_head=ready, first_sample=first, last_sample=final,
                post_count=100, first_done=1000000, second_done=2100000, second_start=1610500,
                stage_count=n*10, guest_count=100+final, wall_count=100+final+17, poll_total=1+miss,
                polls=[dict(index=0,lo=first+100,hi=first+200,head=ready)],
                trace=dict(problems=[],lost=False,full=False,error_seen=False,jobs=rows),
                pi=[dict(launch_lo=25,launch_hi=40,len_lo=35,join_lo=90,join_hi=100,status=0)]*43,
                pages=[dict(cart=0x3700000+j*131072,bytes=131072,lba=j) for j in range(n)],
                feedback=dict(block=block,position=i,pattern=pattern,policy=policy,issued=n,
                              ready=ready,clean=clean,decision_count=7,
                              next_n=7 if policy=="ready4" and i in (0,1,2,3,7) else 8,
                              next_clean=(i % 4) if n == 7 else 0)))
    return dict(mode="image_c",cases=cases,timing_usable=True,trace_usable=True), dict(media=priors)


class FeedbackScore(unittest.TestCase):
    def test_priced_blocks_use_the_real_poll_delay(self):
        capture, prior = examples()
        src = capture["cases"][0]
        rows = []
        for b,policy in enumerate(("fixed8","priced","priced","fixed8")):
            for j,gate in enumerate(GATES):
                first = gate+120
                end = first+100
                # Single successful observation and a zero drain.
                facts = dict(block=b,position=j,policy=policy,pattern="j",target=gate,
                             issued=8,ready=8,clean=0,strikes=0,wait=0,
                             next_n=8,next_clean=0,next_strikes=0,decision_count=9)
                rows.append(dict(src,case=f"w{len(rows):02d}",poll_total=1,first_head=8,
                                 second_start=1350100,second_done=1900000,first_sample=first,
                                 last_sample=end,guest_count=100+end,wall_count=120+end,
                                 polls=[dict(index=0,head=8,lo=100+first,hi=100+end)],feedback=facts))
        capture["cases"] = rows
        self.assertEqual(score(capture,prior,priced=True)["metrics"]["saved_jobs"],0)
        rows[11]["feedback"]["wait"] = 10
        with self.assertRaisesRegex(ValueError,"does not replay"):
            score(capture,prior,priced=True)
        rows[11]["feedback"]["wait"] = 0
        rows[11]["second_done"] = rows[11]["first_sample"]+1
        with self.assertRaisesRegex(ValueError,"PI still occupied"):
            score(capture,prior,priced=True)

    def test_policy_cost_paid_once(self):
        result = score(*examples())
        m = result["metrics"]
        self.assertEqual((m["fixed8_late_windows"],m["ready4_late_windows"]),(5,2))
        self.assertEqual(m["saved_elapsed"],9000)
        self.assertEqual(m["saved_stage_and_elapsed"],9040)
        self.assertEqual(m["saved_jobs"],4)
        self.assertEqual(m["ready4_mean_decision"],7)

    def test_misses_and_placements_are_observations(self):
        for field in ("ready","next_n","cart","decision_count"):
            capture,prior = examples()
            case = capture["cases"][8]
            target = case["pages"][0] if field == "cart" else case["feedback"]
            target[field] += 64
            with self.assertRaises(ValueError):
                score(capture,prior)
