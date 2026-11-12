import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] /
                       'benchmarks/n64/g3_champ16k_runtime_v1'))
import rdram_ledger
from check_ledger import check_ledger
from visitor_solver_v2 import (_known_regions, _solve_pinned, _v2_validate,
                               _choose_tokenizer, trace_decode, CART_TAIL, USB_START)


class VisitorPlacementV2Tests(unittest.TestCase):
    def setUp(self):
        parts = [dict(name='.text.visitor_ui_run', section='.text',
                      start=0x80000000, end=0x80000010,
                      source='obj/visitor_ui.o', map_line=1)]
        total = rdram_ledger.END - 65536 - 0x80000010
        self.rows = rdram_ledger.annotate_visitor(
            rdram_ledger.ledger([('.text', 0x80000000, 16)], parts, 42, total,
                                guarded=False))
        self.doc = dict(ledger_version='visitor-v2',
                        tokenizer_location='cart_sdram',
                        tokenizer_cart_asset=dict(rom_offset=0x60000, bytes=756776),
                        elf_sha256='a'*64, rom_sha256='b'*64,
                        tokenizer_sha256='c'*64, id_map_sha256='d'*64,
                        base_rom_sha256='e'*64,
                        rows=self.rows, total_bytes=8388608,
                        sampled_heap_used_bytes=42,
                        sampled_heap_free_bytes=total-42,
                        sampled_rdram_highwater_bytes=16+42+65536,
                        unaccounted_bytes=0, move_candidate_bytes=0,
                        review_required_bytes=0, stack_measurement=None)

    def test_ledger_fails_closed_on_any_unjustified_row(self):
        self.assertEqual(check_ledger(self.doc)['verdict'], 'PASS_LEDGER_V2_LIMITED')
        for field, replacement in [
            ('criterion', '3'),
            ('criterion_reason', 'linked state, must reside!'),
            ('touches_per_token', 'made up'),
        ]:
            with self.subTest(field=field):
                doc = copy.deepcopy(self.doc)
                doc['rows'][0][field] = replacement
                self.assertEqual(check_ledger(doc)['verdict'], 'FAIL')
        doc = copy.deepcopy(self.doc)
        next(r for r in doc['rows'] if r['name']=='HEAP')['criterion'] = '2'
        self.assertEqual(check_ledger(doc)['verdict'], 'FAIL')

    def test_stack_proxy_provenance_fail_closed(self):
        stack = next(r for r in self.rows if r['name'] == 'stack reserve')
        stack['measured_highwater_bytes'] = 14704
        self.doc['stack_measurement'] = dict(evidence_class='MEASURED-PHYS',
            matched_elf=False, binary_sha_verified=False, observed_bytes=14704,
            elf_sha256='9'*64, rom_sha256='8'*64, capture='/example/run')
        self.assertEqual(check_ledger(self.doc)['verdict'], 'PASS_LEDGER_V2_LIMITED')
        doc = copy.deepcopy(self.doc)
        doc['stack_measurement']['matched_elf'] = True
        self.assertEqual(check_ledger(doc)['verdict'], 'FAIL')
        doc = copy.deepcopy(self.doc)
        doc['stack_measurement']['observed_bytes'] = 65000
        self.assertEqual(check_ledger(doc)['verdict'], 'FAIL')

    def test_region_schema_overlaps_lifetimes_and_exclusions(self):
        regions, heap = _known_regions(self.doc)
        self.assertEqual(regions[0][2], 0)
        self.assertEqual(regions[-1][2], 0x7f0000)
        self.assertEqual(len(_v2_validate(regions)), 2)
        solved = _solve_pinned(regions, None)
        self.assertEqual([(p['tier'],p['offset_bytes']) for p in solved['placements']],
                         [('rdram',0),('rdram',0x7f0000)])
        with self.assertRaises(ValueError):
            _v2_validate(regions+[('bad_overlap','rdram',0,32,16,'invalid')])
        with self.assertRaises(ValueError):
            _v2_validate(regions+[('bad_align','cart_rom',3,128,16,'invalid')])
        with self.assertRaises(ValueError):
            _v2_validate(regions+[('usb','cart_rom',USB_START,128,16,'invalid')])
        with self.assertRaises(ValueError):
            _v2_validate(regions+[('tail','cart_rom',CART_TAIL,128,16,'invalid')])

    def test_highs_residency_decision_obeys_peak_policy(self):
        traced = dict(pi_ticks=135737)
        self.assertEqual(_choose_tokenizer(7830992, 7540144, traced)['choice'],
                         'cart_sdram')
        self.assertEqual(_choose_tokenizer(7400000, 7350000, traced)['choice'],
                         'rdram')
        with self.assertRaises(ValueError):
            _choose_tokenizer(8000000, 7800000, traced)

    def test_trace_requires_complete_real_counters(self):
        good=dict(passed=True,tokens=1,lines=[
            'VISITOR,TOK_DECODE,id=41,bytes=2,pi_ticks=1000,pi_reads=2,pi_bytes=10,'
            'wall_ticks=1200,ticks_per_sec=46875000,hex=ff00'])
        self.assertEqual(trace_decode(good)['pi_requests'], 2)
        with self.assertRaises(ValueError):
            trace_decode({**good,'tokens':2})
        with self.assertRaises(ValueError):
            trace_decode({**good,'passed':False})


if __name__ == '__main__':
    unittest.main()
