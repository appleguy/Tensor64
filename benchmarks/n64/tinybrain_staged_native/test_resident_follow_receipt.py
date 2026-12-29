import unittest
from test_resident_expert_receipt import sample
from resident_follow_receipt import validate


def fixture(tokens=(31928,21661,25,7)):
    raw=sample(tokens).replace("TBRX","TBRG").replace("tbrx28","tbrg28")
    rows=[]
    extra=0
    for row in raw.splitlines():
        if ",PHASE," in row:
            i=int(row.split(",i=")[1].split(",")[0])
            n=(0,120,18)[min(i,2)]
            settle=n*234375
            fee=settle+3 if n else 0
            extra+=fee
            row=row.replace("ticks=100,",f"ticks={100+fee},")
        if ",RAIL," in row and n:
            row=row.replace("select=1,","select=2,").replace("restore=1",f"restore={fee}")
        if ",op=0," in row:
            v=int(n>0)
            rows.append(f"TBRG,LIST,i={i},lists={n},posted={16*n},joined={16*n},hints={8*n},"
                        f"closed={n},pending={4*n},quiet={12*n}")
            rows.append(f"TBRG,SPAN,i={i},setup={v},publish={v},wait={v},off={v},settle={settle},"
                        f"close={settle+v},pi_pending={v},pi_quiet={v}")
        if ",op=5," in row and n:
            row=row.replace("wall=30,reader=16,copy=0,rail=15,",
                            f"wall={30+fee},reader={16+fee},copy=0,rail={15+fee},")
        if ",IDS," in row:
            prefix,_,total=row.rpartition("=")
            row=prefix+"="+str(int(total)+extra)
        rows.append(row)
    return "\n".join(rows)


class Follow(unittest.TestCase):
    def test_chain(self):
        for tokens in ((7,), (2,1), (9,8,3,7), (31928,21661,25,7), (9,10,11,12)):
            x=validate(fixture(tokens))
            self.assertEqual(len(x["phases"]),len(tokens)+1)

    def test_reject(self):
        for a,b in (("closed=120","closed=119"),("hints=960","hints=961"),
                    ("settle=28125000","settle=1"),("pending=480","pending=479"),
                    ("joined=1920","joined=0"),("pi_pending=1","pi_pending=9"),
                    ("TBRG,SPAN,i=1","TBRG,SPAN,i=0"),("tbrg28","tbrf28")):
            with self.assertRaises(ValueError):
                validate(fixture().replace(a,b,1))
        for bad in ("TBRG,NO_CART,issued=0",sample(),fixture().splitlines()[-1]):
            with self.assertRaises(ValueError):
                validate(bad)

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24
