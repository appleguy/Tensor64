"""Confirm Q6 backing reservation and execution lengths on the observed layout."""
from pathlib import Path
import json
from tempfile import TemporaryDirectory
import unittest

import joint_imem_v8 as imem
import linked_pages_v8 as pages
import planned_session

class PaddedStrip(unittest.TestCase):
    def test_stock_padding(self):
        embed = imem.HERE.parent/'tinybrain_packed_kernels/embed.S'
        text = embed.read_text()
        stock = imem.Binding((),None)
        self.assertEqual(imem.apply(embed,text,stock,strip_linked=True), text)
        padded = imem.Binding((),None,strip_backing='stock-padded')
        out = imem.apply(embed,text,padded,strip_linked=True)
        self.assertIn('tb_pk_strip_end:\n.space 1720 - (tb_pk_strip_end - tb_pk_strip_start), 0', out)
        self.assertLess(out.index('tb_pk_strip_slot_end:'),out.index('tb_pk_q8_start:'))
        self.assertEqual(pages.images('stock-padded'), pages.images('stock'))

    def test_link(self):
        dev = imem.HERE/'development/v6'
        desc = json.loads((dev/'description_v8.json').read_text())
        scheduled = dev/'step5r2/scheduled'
        nm = (scheduled/'link.nm').read_text()
        base = imem.verify_symbols(nm,'scheduled')
        start, stop = [int(v,16) for v in base['strip'][:2]]
        end = start + pages.images()['strip'][0]
        rows = nm.replace(f'{stop:x} R tb_pk_strip_end',
                          f'{end:x} R tb_pk_strip_end\n{stop:x} R tb_pk_strip_slot_end')
        self.assertEqual(imem.linked_strip(rows),'stock-padded')
        for bad in (nm, rows.replace('tb_pk_strip_slot_end','missing'),
                    rows.replace(f'{stop:x} R tb_pk_strip_slot_end',f'{end:x} R tb_pk_strip_slot_end')):
            with self.assertRaises(ValueError):
                imem.verify_symbols(bad,'stock-padded')
        with self.assertRaises(ValueError):
            imem.verify_symbols(rows,'stock')
        original = scheduled/'selected-program.json'
        before = json.loads(original.read_text())
        with TemporaryDirectory() as folder:
            root = Path(folder)
            link = root/'fixture.nm'
            link.write_text(rows)
            rebound = planned_session.rebind(original,desc,link,root,head_strip='auto')
            plan = imem.load(rebound,desc)
            self.assertEqual(plan.strip_backing,'stock-padded')
            result = json.loads(rebound.read_text())
        self.assertEqual(plan.link['strip'],[hex(start),hex(end),'0x0'])
        self.assertEqual(result['drains'],before['drains'])
        for a,b in zip(before['visits'],result['visits'],strict=True):
            for key in ('id','pc','backing','load'):
                self.assertEqual(a[key],b[key])
            if a['id']=='strip' and a['load']:
                self.assertLess(b['ticks'],a['ticks'])
            else:
                self.assertEqual(a['ticks'],b['ticks'])

# Codex GPT-6 program_generalization · 01a2c377-692a-7e12-80d1-82a74a42227d · trial-r79.1
