"""Meaningful failures: row corruption, table boundaries, finite capacity and deadlines."""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from replay import (ARCH, CANONICAL, HERE, Cache, Config, Layout, contiguous_groups,
                    decode_row, oracle_row, parity, replay, token_records)


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = Config(json.loads((CANONICAL / ARCH).read_text()))
        cls.naive, cls.packed = (Layout(cls.cfg, n) for n in ('naive34', 'packed15'))

    def records(self, layout, seq=None, **kw):
        return list(token_records(self.cfg, {'test': seq or [7]*16}, layout, **kw))

    def test_canonical_scalar_functions(self):
        self.assertEqual(parity(self.cfg, CANONICAL)['canonical_export_hash_comparisons'], 8192)

    def test_prime_rounding(self):
        self.assertNotEqual(self.cfg.rows, self.cfg.arch['engram_v2']['rows'])
        self.assertEqual(sum(self.cfg.table_rows)*34, 427824992)

    def test_naive_edge_two_plus_32_and_exact_boundary(self):
        self.assertEqual([s[2] for s in self.naive.spans(0, 15)], [2, 32])
        self.assertEqual([s[2] for s in self.naive.spans(0, 255)], [34])

    def test_all_256_naive_residues(self):
        self.assertEqual(sum(len(self.naive.spans(0, i))>1 for i in range(256)), 16)
        self.assertEqual(sum(len(self.packed.spans(0, i))>1 for i in range(256)), 0)

    def test_packed15_padding_and_table_tail(self):
        for t, n in enumerate(self.cfg.table_rows):
            self.assertEqual(self.packed.sector(self.packed.base[t])[-2:], b'\xA5'*2)
            for layout in (self.naive, self.packed):
                spans = layout.spans(t, n-1)
                self.assertTrue(all(s[0]<layout.base[t]+layout.counts[t] for s in spans))
                actual = b''.join(layout.sector(l)[o:o+c] for l,o,c,_ in spans)
                self.assertEqual(actual, oracle_row(t,n-1))
                self.assertEqual(decode_row(actual), decode_row(oracle_row(t,n-1)))

    def test_cache_lru_is_finite(self):
        cache = Cache(2)
        cache.put(1,b'a');cache.put(2,b'b');cache.get(1);cache.put(3,b'c')
        self.assertIsNone(cache.get(2));self.assertEqual(cache.peak,2)
        zero=Cache(0);zero.put(1,b'x');self.assertIsNone(zero.get(1))

    def test_contiguous_coalescing_bound(self):
        self.assertEqual(contiguous_groups([1,2,3,5,6],2), [[1,2],[3],[5,6]])

    def test_cold_and_warm_are_bounded(self):
        recs=self.records(self.packed)
        cold,_=replay(recs,self.packed,cache_sectors=64)
        warm,_=replay(recs,self.packed,cache_sectors=64,warm=True)
        none,_=replay(recs,self.packed,cache_sectors=0,warm=True)
        self.assertEqual(cold['cache_misses'],20) # 8 initial + 8 second + 4 trigram changes
        self.assertEqual(warm['cache_misses'],0)
        self.assertEqual(none['cache_misses'],16*8)
        self.assertLessEqual(warm['cache_peak_sectors'],64)

    def test_any_miss_rejects_hidden_io(self):
        stat,_=replay(self.records(self.packed,slack=7),self.packed,cache_sectors=0)
        self.assertEqual(stat['consumer_misses'],16)
        self.assertTrue(stat['fully_hidden_claim_rejected'])
        ontime,_=replay(self.records(self.packed,slack=8),self.packed,cache_sectors=0,exposure_slack=8)
        self.assertEqual(ontime['consumer_misses'],0)
        self.assertFalse(ontime['fully_hidden_claim_rejected'])
        self.assertFalse(ontime['physical_candidate_claim'])

    def test_consumer_late_serial_retained(self):
        stat,_=replay(self.records(self.packed),self.packed,cache_sectors=0,late=True)
        self.assertEqual(stat['consumer_misses'],16)
        self.assertEqual(stat['late_max'],8)

    def test_finite_row_slot_backpressure(self):
        recs=self.records(self.packed,seq=[7,8],slack=20,period=1)
        one,_=replay(recs,self.packed,row_slots=1,cache_sectors=0)
        two,_=replay(recs,self.packed,row_slots=2,cache_sectors=0)
        self.assertEqual(one['consumer_misses'],1)
        self.assertEqual(two['consumer_misses'],0)
        self.assertEqual(one['buffer_backpressure_tokens'],1)

    def test_no_reuse_after_cache_eviction(self):
        stat,_=replay(self.records(self.packed),self.packed,cache_sectors=1)
        # Eagerly scatter the one resident final-table sector before admitting
        # misses. It stays useful from token 3 on, but all seven others miss.
        self.assertEqual(stat['cache_misses'],115)
        self.assertEqual(stat['cache_hits'],13)
        self.assertEqual(stat['wrong_rows'],0)

    def test_wrong_sector_kills_layout(self):
        bad=Layout(self.cfg,'packed15');bad.sector=lambda lba:bytes(512)
        with self.assertRaisesRegex(AssertionError,'wrong row'):
            replay(self.records(bad),bad)

    def test_service_exhaustion_does_not_fabricate_samples(self):
        service={'domain':'test only','samples':[{'total_ticks':1}]}
        with self.assertRaisesRegex(ValueError,'exhausted'):
            replay(self.records(self.packed),self.packed,service=service)

    def test_no_issue_before_token_known_and_no_slot_reuse(self):
        events=[]
        stat,tokens=replay(self.records(self.packed,period=1,slack=10),self.packed,
                           row_slots=2,cache_sectors=0,events=events)
        releases={e['position']:e['at'] for e in events if e['kind']=='token_known'}
        frees={}
        for event in events:
            if event['kind']=='sd_issue': self.assertGreaterEqual(event['at'],releases[event['position']])
            if event['kind']=='row_slot_acquire': self.assertGreaterEqual(event['at'],frees.get(event['slot'],0))
            if event['kind']=='consumer': frees[event['slot']]=event['at']
        self.assertEqual(stat['descriptor_peak'],8)

    def test_packet_rejects_data_and_identity_corruption(self):
        exe=HERE/'packet_verify'
        if not exe.exists(): self.skipTest('compile packet_verify first')
        with tempfile.TemporaryDirectory(dir=HERE) as td:
            td=Path(td)
            packet=bytearray((HERE/'generated/packed15.packet').read_bytes())
            sectors=bytearray((HERE/'generated/packed15.sectors').read_bytes())
            sectors[20]^=1 # first actual sector byte
            (td/'bad.sectors').write_bytes(sectors)
            run=subprocess.run([str(exe),str(HERE/'generated/packed15.packet'),str(td/'bad.sectors')],capture_output=True)
            # The touched sparse sector need not use byte zero. Corrupt all payloads.
            if run.returncode==0:
                for off in range(20,len(sectors),516):sectors[off:off+512]=b'\0'*512
                (td/'bad.sectors').write_bytes(sectors)
                run=subprocess.run([str(exe),str(HERE/'generated/packed15.packet'),str(td/'bad.sectors')],capture_output=True)
            self.assertNotEqual(run.returncode,0)
            self.assertIn(b'wrong row',run.stderr)
            packet[120]^=1 # first row ID (header96 + token20 + table4)
            (td/'bad.packet').write_bytes(packet)
            run=subprocess.run([str(exe),str(td/'bad.packet'),str(HERE/'generated/packed15.sectors')],capture_output=True)
            self.assertNotEqual(run.returncode,0)
            self.assertIn(b'hash identity',run.stderr)


if __name__=='__main__':unittest.main(verbosity=2)
