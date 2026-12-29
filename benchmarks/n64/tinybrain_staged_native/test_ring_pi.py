"""One- and two-landing grant, timing and ownership regressions."""
from dataclasses import replace
import unittest
from test_joint_ring import sample, g, j, r


def fixture(delay=180):
    w=sample()
    ram=g.grant([(0x80002000,0x80002200),(0x80003000,0x80003200)])
    return replace(w,ring=replace(w.ring,split_pi=True,allow_single=True),
        requests=tuple(replace(req,sd=g.ticks(delay)) for req in w.requests),
        grants={**w.grants,"rdram":ram})


def solve(w):
    p,b,_=j.plan(w,refine=False)
    return p,b,j.emit(w,p)


class Lookahead(unittest.TestCase):
    def test_fast(self):
        w=fixture()
        p,b,rows=solve(w)
        self.assertLess(p.result.makespan,b.result.makespan)
        self.assertEqual(max(x[3] for x in rows),1)
        self.assertTrue(any(p.witness[t.events["pi_issue"]].start<p.witness[u.consumers[0]].end
                            for u,t in zip(p.transfers,p.transfers[1:])))
        self.assertEqual(b.traffic,p.traffic)
        self.assertEqual(p.traffic.pi_bytes,2048)
        print("3 pages 8 descriptors",p.result.makespan,b.result.makespan)
        j.emit(w,j.plan(w)[0])

    def test_cost(self):
        w=fixture()
        high=replace(w,ring=replace(w.ring,overlap_cost=1500))
        p,b,rows=solve(high)
        self.assertEqual(p.result.makespan,b.result.makespan)
        self.assertEqual(max(x[3] for x in rows),0)
        slow=fixture(3000)
        self.assertEqual(max(x[3] for x in solve(slow)[2]),0)

    def test_bad(self):
        w=fixture()
        p,b,rows=solve(w)
        i=next(i for i,x in enumerate(rows) if x[0] and x[1]=="PI_ISSUE" and rows[i+1][1]=="USE")
        k=rows[i][0]
        self.assertEqual(rows[i-1][1],"SD_READY")
        for a in (rows[:i-1]+rows[i:],rows[:i]+rows[i+1:],rows[:i+2]+rows[i+3:]):
            with self.assertRaises(ValueError):
                r.verify(w,p,a)
        with self.assertRaises(ValueError):
            j.emit(replace(w,eligible=w.eligible-{w.requests[k].id}),p)
        with self.assertRaises(ValueError):
            solve(replace(w,grants={**w.grants,"rdram":g.grant(w.grants["rdram"].windows[:1]*2)}))
        with self.assertRaises(ValueError):
            j.emit(replace(w,ring=replace(w.ring,independent=False)),p)

    def test_owner(self):
        w=fixture()
        w=replace(w,eligible=frozenset((w.requests[2].id,)))
        p,b,rows=solve(w)
        self.assertLess(p.result.makespan,b.result.makespan)
        for k in range(1,4):
            a=p.transfers[k-1]
            t=p.transfers[k]
            self.assertEqual(k==2,p.witness[t.events["pi_issue"]].start<p.witness[a.events["ram_release"]].start)


if __name__=="__main__":
    unittest.main()
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
