"""Sparse issue/join observer receipt using synthetic Count cuts."""
import unittest
from cpu_window_receipt import decode


def sample():
    spans = []

    def emit(kind, t, ticks, group, request=0, b=0, c=0):
        spans.append(f"TBDS,JPISPAN,n={len(spans)},k={kind},l=6,s={t},t={ticks},"
                     f"id={group},a={request},b={b},c={c}")

    for role in range(4):
        g = role + 52
        for i in range(8):
            t = (role*8+i)*30
            emit(18,t+6,0,g,i+1,64)
            for j in range(5):
                emit(24+j,t+2+j,1,g,i+1)
            emit(10,t+1,7,g,i,3)
            emit(10,t+8,1,g,i,4,1)
            for j,k in enumerate((29,19,30,31,32)):
                emit(k,t+10+j,1,g,i+1)
            emit(20,t+12,2,g,i+1)
            emit(10,t+9,7,g,i,4)
            emit(23,t+17,8,g,i+1,64)
        emit(16,role*240,240,role+1)
    emit(1,0,960,0)
    return ["TBDS,PHASE,i=2,ticks=1000,", "TBDS,AP,",
            f"TBDS,JPIMETA,i=2,hz=46875000,open=1,done=1,base=0,ticks=1000,rows={len(spans)},drop=0",
            *spans,"TBDS,IDS,steps=3,"]


class PiWindow(unittest.TestCase):
    def test_partition(self):
        clean, result = decode(sample(), scope="pi")
        self.assertEqual(len(clean), 3)
        self.assertEqual(len(result["pi_dependencies"]), 32)
        totals = result["exclusive_ticks"]
        self.assertEqual(sum(totals.values()), 960)
        self.assertEqual(totals["PI join ack"], 32)
        self.assertEqual(totals["PI timing restore"], 32)
        self.assertNotIn("PI restore", totals)

    def test_wrong_boundary_action_or_scope(self):
        for key,old,new in [(20,",t=2,",",t=1,"),(24,",a=1,",",a=2,"),
                            (10,",c=0",",c=1"),(27,",t=1,",",t=0,")]:
            lines = sample()
            i = next(i for i,line in enumerate(lines) if f",k={key}," in line)
            lines[i] = lines[i].replace(old,new)
            with self.assertRaises(ValueError):
                decode(lines,scope="pi")
        with self.assertRaises(ValueError):
            decode(sample(),scope="attention")

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79.1
