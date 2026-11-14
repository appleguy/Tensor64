import io, json, unittest
from unittest.mock import patch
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
    def test_geometry_rejects_invalid_protection_and_uint32_values(self):
        sd={'card_first_lba':0, 'card_last_lba':2**32-1, 'extents':[[10,5]]}
        self.assertFalse(m.geometry(2**32-1,1,sd)['free_space_verified'])
        for start, count in ((0,2**32), (True,1), (0,True), (2**32,1)):
            with self.subTest(start=start,count=count), self.assertRaises(ValueError):
                m.geometry(start,count,sd)
        for extents in ([], [[10,0]], [[10,-1]], [[-1,3]], [[2**32-1,2]],
                        [[True,1]], [[10]], [[10,5], [30,0]]):
            with self.subTest(extents=extents), self.assertRaises(ValueError):
                m.geometry(20,1,{**sd,'extents':extents})
        for first,last in ((-1,10), (0,2**32), (11,10), (False,10)):
            with self.subTest(first=first,last=last), self.assertRaises(ValueError):
                m.geometry(20,1,{**sd,'card_first_lba':first,'card_last_lba':last})
        for start,count in ((9,2),(14,1),(10,5)):
            with self.assertRaises(ValueError): m.geometry(start,count,sd)
        self.assertEqual(m.geometry(15,1,sd)['first_lba'],15)
    def test_layout(self):
        for x in m.layouts():
            self.assertLessEqual(x['cart_size'],x['cart_capacity']); p=0
            for s in x['sections']:
                self.assertEqual(s['offset'],p); p+=s['size']
            self.assertEqual(p,x['cart_size'])
            self.assertEqual(x['removed_row_extent']['size'],x['vocab']*m.ROW)

    def test_layout_rejects_duplicate_and_generated_id_collisions(self):
        original = Path.read_text
        for case in ('baseline_duplicate', 'variant_duplicate', 'descriptor', 'padding'):
            def altered(path, *args, **kwargs):
                raw = original(path, *args, **kwargs)
                if path.name == 'pinned_16k.json' and case == 'baseline_duplicate':
                    obj = json.loads(raw); obj['sections'][1]['id'] = obj['sections'][0]['id']
                    return json.dumps(obj)
                if path.name == 'counterfactual_layouts.json' and case != 'baseline_duplicate':
                    obj = json.loads(raw); sections = obj['variants'][0]['cart']['sections']
                    if case == 'variant_duplicate': sections[1]['id'] = sections[0]['id']
                    elif case == 'descriptor': sections[-1]['id'] = 'sd_row_descriptor_hypothesis'
                    else: sections[-1]['id'] = 'new_alignment_before_sd_row_descriptor_hypothesis'
                    return json.dumps(obj)
                return raw
            with self.subTest(case=case), patch.object(Path, 'read_text', altered), self.assertRaisesRegex(ValueError, 'identity'):
                m.layouts()

if __name__=='__main__': unittest.main()
