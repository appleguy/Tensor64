"""Synthetic wire/printf-shaped lines exercise validation, not physical evidence."""
import struct
import unittest
import json
from pathlib import Path
import runtime_log


def fixture(arm):
    ident = {'arm': arm, 'mode': 'stamp', 'build_id': 'a' * 64}
    expected = [[str(i), str(i + 3), str(i + 7), f'{i + 1:08x}'] for i in range(128)]
    phases = (1, 4) if arm == 'A' else (2, 3, 4)
    rows = [[], []]
    for token in (16, 17, 18, 19, 112, 113, 114, 115):
        for load in range(10):
            for phase in phases:
                for event in range(1, 6):
                    part = (token + load + phase + event) % 2
                    seq = len(rows[part])
                    packed = struct.pack('>8I', seq, 100, token, load | phase << 4 | event << 7, 0, 0, 0, 0)
                    rows[part].append('L9RAW,part=%d,i=%d,%s' % (part, seq, packed.hex()))
    lines = [f'L9IDENT,id={ident["build_id"]},arm={arm},mode=stamp',
             f'L9PART,experimental=1,clock=epoch,main={len(rows[0])},main_lost=0,irq={len(rows[1])},irq_lost=0']
    lines += ['L9ANCH,i=%d,hi=00000000,lo=%08x' % (i, 100 + i) for i in range(128)]
    lines += rows[0] + rows[1]
    lines += ['T64BENCH,G3_MEMORY_GUARD,checks=255,heap=ok,stack=ok']
    lines += ['T64BENCH,G3_SUSTAINED_TOKEN,index=%s,input=%s,id=%s,crc=%s,total_ticks=1,ticks_per_sec=46875000' % tuple(row) for row in expected]
    phases_per_load = 3 if arm == 'B' else 2
    lines += [f'T64BENCH,G3_SUSTAINED_DONE,tokens=128,prompt=128,kv_positions=255,rdram_highwater_bytes=8000000,heap_peak_used_bytes=1,transfers={2550 * phases_per_load},synthetic=0']
    if arm == 'B':
        lines += ['T64BENCH,G3_RING_RELEASE_ACCOUNT,loads=2550,transfers=7650,pi_bytes=3515654400,max_in_flight=1,in_flight=0,front_slots=3,tail_slots=4,expert_slots=3,front_bytes=198144,tail_bytes=685184,expert_bytes=495360,ring_bytes=4821248']
    lines += ['STATUS,heldout_x5_v6,passed']
    return '\n'.join(lines) + '\n', ident, expected


class RuntimeLog(unittest.TestCase):
    def test_pinned_expected_file(self):
        lock = json.loads(runtime_log.LOCK.read_text())
        path = Path('/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/expected-t75.txt')
        self.assertEqual(len(runtime_log.expected_file(path, lock['expected_t75_sha256'])), 128)
        with self.assertRaises(ValueError): runtime_log.expected_file(path, '0' * 64)

    def test_both_actual_formats_and_integrity(self):
        for arm in 'AB':
            with self.subTest(arm=arm):
                log, identity, expected = fixture(arm)
                result = runtime_log.parse(log, identity, expected)
                self.assertEqual((result['guards'], result['token_count']), (255, 128))
                self.assertTrue(result['epoch_unverified'])
                self.assertFalse(result['physical_provenance_verified'])
                for bad in (log.replace('checks=255', 'checks=254'),
                            log.replace('id=7,crc=00000001', 'id=8,crc=00000001', 1),
                            log.replace('rdram_highwater_bytes=8000000', 'rdram_highwater_bytes=9000000'),
                            log.replace('STATUS,heldout_x5_v6,passed', 'STATUS,heldout_x5_v6,failed'),
                            log + 'ERROR,X5_CASE,case=x,rep=0\n',
                            log.replace('main_lost=0', 'main_lost=1'),
                            log.replace('event-never-used', 'event-never-used') + 'STATUS,heldout_x5_v6,passed\n'):
                    with self.assertRaises(ValueError): runtime_log.parse(bad, identity, expected)

    def test_correctness_only_does_not_waive_timing_or_identity(self):
        log, identity, expected = fixture('B')
        overflow = log.replace('main_lost=0', 'main_lost=1')
        with self.assertRaises(ValueError): runtime_log.parse(overflow, identity, expected)
        result = runtime_log.parse(overflow, identity, expected, correctness_only=True)
        self.assertTrue(result['correctness_only'])
        self.assertTrue(result['epoch_unverified'])
        self.assertFalse(result['physical_provenance_verified'])
        self.assertIsNone(result['main_records'])
        with self.assertRaisesRegex(ValueError, 'identity'):
            runtime_log.parse(overflow.replace('L9IDENT,', 'WRONG,'), identity, expected, correctness_only=True)
        with self.assertRaisesRegex(ValueError, 'runtime guard'):
            runtime_log.parse(overflow.replace('checks=255', 'checks=254'), identity, expected, correctness_only=True)

    def test_reject_missing_phase_even_when_counts_match(self):
        log, identity, expected = fixture('B')
        # Change a valid done record into an eligible event without changing sequence/count.
        lines = log.splitlines()
        for i, line in enumerate(lines):
            if line.startswith('L9RAW,'):
                prefix, hexdata = line.rsplit(',', 1)
                values = list(struct.unpack('>8I', bytes.fromhex(hexdata)))
                if (values[3] >> 7) & 7 == 3:
                    values[3] = (values[3] & ~(7 << 7)) | (1 << 7)
                    lines[i] = prefix + ',' + struct.pack('>8I', *values).hex()
                    break
        with self.assertRaisesRegex(ValueError, 'missing phase observation'):
            runtime_log.parse('\n'.join(lines), identity, expected)


if __name__ == '__main__':
    unittest.main()
