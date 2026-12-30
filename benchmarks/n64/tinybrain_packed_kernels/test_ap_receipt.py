import unittest
from ap_receipt import validate

def receipt(mode,steps):
    sample=['other\n',f'TBDS,XPI,i={steps+1},pi=48\n']
    for i in range(1,steps+2):
        q,o=(276,254) if i==1 else (12,12)
        n=q*2+o
        sample.append(f'TBDS,AP,i={i},mode={mode},q={q},v={q},o={o},tq=300,tv=220,to=80,'
                      f'loads={mode*n},rep={mode*9},max={mode*2},joined={n}\r\n')
    return sample+['TBDS,IDS,prefill=0,steps=0','other']

class Receipt(unittest.TestCase):
    def test_steps(self):
        for mode in (0,1):
            for steps in range(4):
                lines=receipt(mode,steps)
                got=validate(lines,mode,steps)
                self.assertEqual(len(got['rows']),steps+1)
                self.assertEqual(got['clean_lines'],lines[:2]+lines[-2:])

    def test_counts(self):
        for mode,k,v in [(0,'rep=0','rep=1'),(0,'max=0','max=1'),(0,'loads=0','loads=1'),
                         (1,'i=1','i=2'),(1,'o=254','o=276'),(1,'tq=300','tq=0'),(1,'v=276','v=277'),
                         (1,'loads=806','loads=805'),(1,'joined=806','joined=805'),
                         (1,'rep=9','rep=1'),(1,'rep=9','rep=553'),(1,'max=2','max=97'),
                         (1,'tv=220','tv=4294967296'),(1,'q=276','q=0276')]:
            with self.subTest(mode=mode,key=k):
                lines=receipt(mode,3)
                lines[2]=lines[2].replace(k,v)
                with self.assertRaises(ValueError): validate(lines,mode,3)

    def test_order(self):
        a=receipt(1,3)
        for bad in (a[2:],a[:3]+a[4:],a[:2]+a[3:4]+a[2:3]+a[4:],a+[a[2]],a+['TBDS,IDS,']):
            with self.assertRaises(ValueError): validate(bad,1,3)
        with self.assertRaises(ValueError): validate(a,0,3)
        with self.assertRaises(ValueError): validate(a,1,2)

if __name__=='__main__': unittest.main()
# Author · rate-frontier · Codex GPT-6 · 01a2b940-8c88-7dd0-9cb7-57f139d15df0 · trial-r79.1
