import io, json, unittest
from pathlib import Path
import sd_rows as m

class TestRows(unittest.TestCase):
    def test_edges_corruption(self):
        row=bytes(range(256))+bytes(range(16)); s=m.sector(row)
        self.assertEqual(m.read_row(io.BytesIO(s),0,1),row)
        for i in (-1,1):
            with self.assertRaises(IndexError): m.read_row(io.BytesIO(s),i,1)
        for i in (0,271,272,507,508,511):
            b=bytearray(s); b[i]^=1
            with self.assertRaises(ValueError): m.read_row(io.BytesIO(b),0,1)
        with self.assertRaises(ValueError): m.read_row(io.BytesIO(s[:-1]),0,1)
        with self.assertRaises(ValueError): m.sector(row[:-1])
    def test_geometry(self):
        sd=json.loads((m.WHOLE/'physical_16k_spaces.json').read_text())['sd']; start,n=sd['extents'][0]
        for pos,count in ((start,1),(start-1,2),(sd['card_first_lba']-1,1),(sd['card_last_lba'],2)):
            with self.assertRaises(ValueError): m.geometry(pos,count,sd)
        self.assertEqual(m.geometry(start+n,1,sd)['first_lba'],start+n)
    def test_layout(self):
        for x in m.layouts():
            self.assertLessEqual(x['cart_size'],x['cart_capacity']); p=0
            for s in x['sections']:
                self.assertEqual(s['offset'],p); p+=s['size']
            self.assertEqual(p,x['cart_size'])
            self.assertEqual(x['removed_row_extent']['size'],x['vocab']*m.ROW)

if __name__=='__main__': unittest.main()
