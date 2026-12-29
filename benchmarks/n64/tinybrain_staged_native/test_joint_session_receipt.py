"""Independent lifecycle counters around the existing synthetic mixed waves."""
import re
import unittest

from joint_session_receipt import validate
from test_mixed_issue_receipt import sample as mixed


def sample(tokens=(31928,21661,25,7)):
    rows = mixed(tokens, tag="TBML").splitlines()
    for i,row in enumerate(rows):
        if row.startswith("TBML,RING,"):
            rows[i] = re.sub(r",(sessions|wraps|setup|close|settle)=[0-9]+", r",\1=0",row)
        if row.startswith("TBML,IDS,"):
            rows[i] = row.replace("setup=1,finish=2","setup=101,finish=250002")
            rows[i] = re.sub(r"total=(\d+)",lambda m:f"total={int(m[1])+250100}",rows[i])
    pos = next(i for i,r in enumerate(rows) if r.startswith("TBML,DCACHE,"))
    posted = singles = size = select = wait = 0
    edges = []
    for i,(jobs,miss,volume) in enumerate([(0,0,0),(2,2,1536),(4894,1590,56031232),
                                          (786,2,1536),(1346,2,1536),(450,2,1536)][:len(tokens)+2]):
        posted += jobs
        singles += miss
        size += volume
        select += (0 if not i else 1 if i==1 else 2990001)
        wait += (0 if not i else 20 if i==1 else 11)
        edges.append(f"TBML,SESSION_EDGE,i={i},posted={posted},head={posted},joined={posted},"
                     f"singletons={singles},bytes={size},select={select},wait={wait},refresh=0")
    edges.append(f"TBML,SESSION,open=1,close=1,posted={posted},head={posted},joined={posted},"
                 f"singletons={singles},bytes={size},wraps={posted//64},refresh=0,setup=100,"
                 f"publish={10000*len(tokens)},wait={9*len(tokens)},singleton_select={select},"
                 f"singleton_wait={wait},finish=250000,settle=234375")
    return "\n".join(rows[:pos]+edges+rows[pos:])


class TestSessionReceipt(unittest.TestCase):
    def test_stop_and_cap(self):
        for tokens in ((1,), (3,7), (3,5,1), (31928,21661,25,7), (3,4,5,6)):
            raw = sample(tokens)
            r = validate(raw.splitlines())
            self.assertEqual(r["session"]["posted"],r["state"]["stages"])
            self.assertEqual(r["session"]["singletons"],1592+2*(len(tokens)-1))
            self.assertEqual(r["phases"][1]["singleton"]["calls"],1590)
            self.assertEqual(r["terminal"],raw.splitlines()[-1])

    def test_bad_accounting(self):
        raw = sample()
        for field in ("aux=54424d4c","build=tbml29","sessions=0","head=4896","joined=2,",
                      "singletons=1592","open=1","close=1","wraps=116","refresh=0",
                      "bytes=56032768","setup=100","publish=40000","singleton_select=",
                      "singleton_wait=","finish=250000","settle=234375","overlap=520"):
            with self.subTest(field=field):
                self.assertIn(field,raw)
                with self.assertRaises(ValueError):
                    validate(raw.replace(field,field.replace("=","=9"),1))
        row = next(r for r in raw.splitlines() if r.startswith("TBML,SESSION_EDGE,i=2,"))
        for bad in (mixed(),raw.replace(row,""),raw.replace(row,row+"\n"+row),
                    raw.splitlines()[-1],raw.replace("TBML,RPI,","TBMS,RPI,")):
            with self.assertRaises(ValueError):
                validate(bad)
        with self.assertRaises(ValueError):
            validate(raw,physical=False)


# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
