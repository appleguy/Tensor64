"""Matched HALF activation reload and resident receipts."""
import re
import unittest

import plan_observation as obs
from test_router_prefill import prep_wire


def q6h_wire(name, tokens=(31928,21661,25,7)):
    hot = int(obs.Q6H[name][1])
    dma = 8 if hot else 96
    lines = prep_wire("tinybrain-router-prep-make", tokens)
    rows = []
    for i in range(2, len(tokens)+1):
        for layer in (0,3,6,9,10,11):
            rows.append(f"TBDS,Q6H,i={i},l={layer},hot={hot},n=4,calls=48,fall=0,reuse={44*hot},"
                        f"dma={dma},bytes={288*dma},kicks=96,prep=1,work=2,tail=1,drain=1,wall=5\n")
        for key in (f"PHASE,i={i},ticks=", f"OP,i={i},op=7,wall="):
            lines = re.sub(key+r"(\d+)",lambda m:key+str(int(m[1])+30),lines)
    lines = re.sub(r",total=(\d+)\nTBDS,STATE",
                   lambda m:f",total={int(m[1])+5*len(rows)}\nTBDS,STATE",lines)
    return lines.replace("TBDS,IDS,", "".join(rows)+"TBDS,IDS,")


class Match(unittest.TestCase):
    def test_stops_and_cap(self):
        for name, (pin, _) in obs.Q6H.items():
            for ids in ((7,), (4,1), (4,18,7), (4,18,19,7), (4,18,19,25)):
                result = obs.validate(q6h_wire(name,ids), fixture=name, rom_zhash=pin)
                self.assertEqual(len(result["q6h"]), 6*(len(ids)-1))

    def test_wrong_arm_missing_or_double_count(self):
        ordinary, resident = obs.Q6H
        text = q6h_wire(resident)
        pin = obs.Q6H[resident][0]
        for bad in (q6h_wire(ordinary), re.sub(r"TBDS,Q6H,.*\n","",text,count=1),
                    text.replace("reuse=44","reuse=43",1), text.replace("wall=5\nTBDS,Q6H","wall=8\nTBDS,Q6H",1)):
            self.assertNotEqual(bad, text)
            with self.assertRaises(ValueError):
                obs.validate(bad, fixture=resident, rom_zhash=pin)
