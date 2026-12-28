"""Use the actual token tape convention, with a short invented sequence."""
import unittest

from v8_replay import panel, traces


class Replay(unittest.TestCase):
    source = "PROMPT\ta\t10,20\nOUT\ta\t42,7\n"
    table = [dict(id="a",prompt=2,generated=2)]
    four = ",".join(["3,2,1,0"]*12)
    raw = f"STEP\tRa\t0\t42\t{four},{four}\nSTEP\tRa\t1\t7\t{four}\n"

    def test_replay(self):
        ready = traces(self.raw,panel(self.source,self.table))
        self.assertEqual(ready.splitlines()[0].split("\t")[4:7],["0","20","42"])
        self.assertEqual(ready.splitlines()[1].split("\t")[4:7],["1","42","7"])

    def test_incomplete(self):
        for source in (self.source+self.source,self.source.replace(",7",",8"),
                       self.source.replace("42","7"),self.source.replace("20","32000")):
            with self.assertRaises(ValueError):
                panel(source,self.table)
        for line in ("",self.raw.replace("42","41"),self.raw.replace("3,2","2,2"),
                     self.raw.replace(self.four+",","",1)):
            with self.assertRaises(ValueError):
                traces(line,panel(self.source,self.table))


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.2
