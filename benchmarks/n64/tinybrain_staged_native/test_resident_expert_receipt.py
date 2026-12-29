"""Mock all 30 slots across mixed down formats."""
import unittest
from test_resident_attention_receipt import sample as attention
from resident_expert_receipt import validate,HALF


def sample(tokens=(31928,21661,25,7)):
    rows=[]
    for row in attention(tokens).replace("TBRQ","TBRX").replace("tbrq28","tbrx28").splitlines():
        if ",STATE," in row:
            n=int(row.split(",stages=")[1].split(",")[0])
            row=row.replace(f"stages={n}",f"stages={n-840*(len(tokens)-1)}")
        rows.append(row)
        if ",QKV," not in row:
            continue
        i=int(row.split(",i=")[1].split(",")[0])
        ready=18*784384+12*686080 if i else 0
        batches=(0,150,48)[min(2,i)]
        bypass=batches//2*(784384+686080)-ready
        rows.append(f"TBRX,EXP,i={i},fills={840*(i==1)},hits={840*(i>=2)},bypass={28*max(0,batches-30)},"
                    f"fill_bytes={ready*(i==1)},hit_bytes={ready*(i>=2)},bypass_bytes={bypass}")
        if i:
            for layer in range(12):
                n=4 if layer==11 or i>=2 else (15 if layer==10 else 14) if layer in HALF else 12+layer%2
                rows.append(f"TBRX,USED,i={i},layer={layer},pin={7 if layer in HALF else 3},used={(1<<n)-1}")
    return "\n".join(rows)


class TestExpert(unittest.TestCase):
    def test_passes(self):
        for ids in ((7,),(21,1),(3,5,2,0),(31928,21661,25,7)):
            x=validate(sample(ids))
            self.assertEqual(x["state"]["stages"],sum(p["sd_calls"] for p in x["phases"]))
            for p in x["phases"][2:]:
                self.assertEqual(p["pi_bytes"]-p["sd_bytes"],32305664+18*784384+12*686080)

    def test_faults(self):
        for a,b in (("hits=840","hits=812"),("layer=11,pin=7","layer=11,pin=19"),
                    ("USED,i=2,layer=0,pin=7","USED,i=2,layer=0,pin=14"),
                    ("bypass=504","bypass=476"),("USED,i=4","USED,i=2"),
                    ("layer=3,pin=7","layer=3,pin=3"),("fills=840","fills=0")):
            with self.assertRaises(ValueError):
                validate(sample().replace(a,b,1))

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24
