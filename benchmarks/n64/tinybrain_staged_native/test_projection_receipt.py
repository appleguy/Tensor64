"""Exercise nested real-geometry receipts with made-up clocks."""
import unittest
from test_mixed_trace import fixture
from projection_receipt import validate


def sample(all_roles=False):
    tag = "TBMA" if all_roles else "TBMH"
    rows = fixture().replace("TBMT",tag).replace("tbmt28",tag.lower()+"28")
    total=0
    for i,n in enumerate((0,2400,768)):
        heads,scans,done=(308,39,1) if i else (0,0,0)
        d4=d6=djobs=attn=ajobs=drains=0
        if i and all_roles:
            d4=d6=n//16*6
            djobs=(254 if i==1 else 12)*48
            attn,ajobs,drains=384,(8304 if i==1 else 384),n//16+48
        fields=f"heads={heads},scans={scans},done={done},d4={d4},d6={d6},djobs={djobs},attn={attn},ajobs={ajobs},drains={drains}"
        rows=rows.replace(f"{tag},MIX,i={i}",f"{tag},PROJ,i={i},{fields}\n{tag},MIX,i={i}")
        calls,sectors=n,n*56+3
        for op,count,size in ((9,heads,39385),(7,d4+d6,d4*37+d6*53),(3,attn,336*56+48*102)):
            if count:
                key=f"OP,i={i},op={op},wall=1,reader="
                rows=rows.replace(key+"0,copy=0,rail=0,sd=0,pi=0,reads=0,chunks=0,sectors=0",
                                  key+f"1,copy=0,rail=0,sd=0,pi=0,reads={count},chunks={count},sectors={size}")
                calls+=count
                sectors+=size
        total+=calls+2
        rows=rows.replace(f"LAND,i={i},packets={n}",f"LAND,i={i},packets={calls}")
        rows=rows.replace(f"calls={n+2},sectors={n*56+3},",f"calls={calls+2},sectors={sectors},")
    return rows.replace("3174",str(total))


class Projection(unittest.TestCase):
    def test_arms(self):
        for full in (False,True):
            raw=sample(full)
            result=validate(raw,all_roles=full)
            self.assertEqual(result["phases"][2]["projection"]["head_bytes"],20165120)
            for a,b in (("scans=39","scans=38"),("heads=308","heads=307"),
                        ("done=1","done=0"),("sectors=39385","sectors=39384")):
                with self.assertRaises(ValueError):
                    validate(raw.replace(a,b),all_roles=full)
            with self.assertRaises(ValueError):
                validate(raw,all_roles=not full)


if __name__=="__main__":
    unittest.main()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24
