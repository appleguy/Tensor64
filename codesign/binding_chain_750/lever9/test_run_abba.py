"""Fail-closed ABBA receipt tests using synthetic fixtures only.

These invented rows test validation logic, not model parity or hardware timing.
No files, SC64 modules, network services or console interfaces are accessed.
"""
from copy import deepcopy
import unittest

from codesign.binding_chain_750.lever9 import run_abba_physical as runner


def synthetic_fixture(arm):
    """Invent a structurally valid result; never use this as a measurement."""
    expected = [[str(i), str(i + 3), str(i + 7), f'{i + 1:08x}'] for i in range(128)]
    tokens = [dict(index=str(i), input=host[1], id=host[2], crc=host[3],
                   ticks_per_sec=str(runner.HZ), total_ticks=str(35000000 + i))
              for i, host in enumerate(expected)]
    phases = 3 if arm == 'B' else 2
    peak = 8265136 if arm == 'B' else 7579584
    done = dict(tokens=128, prompt=128, kv_positions=255, synthetic=0,
                rdram_highwater_bytes=peak, heap_peak_used_bytes=1,
                transfers=255 * 10 * phases)
    row = dict(passed=True, physical=True, synthetic_untrained=False,
               errors=[], mismatches=[], runtime_guard=runner.GUARD, tokens=tokens,
               done='T64BENCH,G3_SUSTAINED_DONE,' + ','.join(f'{k}={v}' for k, v in done.items()))
    account = dict(runner.GEOMETRY, loads=2550, transfers=2550 * 3,
                   pi_bytes=255 * runner.WEIGHT_BYTES_PER_TOKEN,
                   max_in_flight=1, in_flight=0)
    telemetry = 'T64BENCH,G3_RING_RELEASE_ACCOUNT,' + ','.join(f'{k}={v}' for k, v in account.items())
    return row, telemetry if arm == 'B' else '', expected


class RunnerValidationTests(unittest.TestCase):
    def test_synthetic_a_and_b_have_distinct_phase_counts(self):
        for arm, phases in (('A', 20), ('B', 30)):
            with self.subTest(arm=arm):
                row, telemetry, expected = synthetic_fixture(arm)
                result = runner.validate_result(row, telemetry, arm, expected)
                self.assertEqual(result['weight_pi_descriptors_per_token'], phases)
                self.assertEqual(result['weight_bytes_per_token'], 13786880)
                self.assertIsNone(result['physical_pi_exclusive_utilization_percent'])

    def test_missing_candidate_account_is_rejected(self):
        row, _, expected = synthetic_fixture('B')
        with self.assertRaisesRegex(ValueError, 'missing or duplicate'):
            runner.validate_result(row, '', 'B', expected)

    def test_total_phases_include_prefill_and_all_three_segments(self):
        for bad_total in (255 * 10 * 2, 128 * 10 * 3):
            with self.subTest(bad_total=bad_total):
                row, telemetry, expected = synthetic_fixture('B')
                row['done'] = row['done'].replace('transfers=7650', f'transfers={bad_total}')
                with self.assertRaisesRegex(ValueError, 'descriptor count'):
                    runner.validate_result(row, telemetry, 'B', expected)

    def test_two_simultaneous_dmas_are_rejected(self):
        row, telemetry, expected = synthetic_fixture('B')
        telemetry = telemetry.replace('max_in_flight=1', 'max_in_flight=2')
        with self.assertRaisesRegex(ValueError, 'accounting mismatch'):
            runner.validate_result(row, telemetry, 'B', expected)

    def test_live_dma_at_completion_is_rejected(self):
        row, telemetry, expected = synthetic_fixture('B')
        telemetry = telemetry.replace(',in_flight=0', ',in_flight=1')
        with self.assertRaisesRegex(ValueError, 'accounting mismatch'):
            runner.validate_result(row, telemetry, 'B', expected)

    def test_hard_limit_remains_fixed_above_permitted_strict_tier(self):
        row, telemetry, expected = synthetic_fixture('B')
        accepted = runner.validate_result(row, telemetry, 'B', expected)
        self.assertTrue(accepted['strict_tier_exceeded'])
        row['done'] = row['done'].replace('rdram_highwater_bytes=8265136',
                                         f'rdram_highwater_bytes={runner.HARD_LIMIT + 1}')
        with self.assertRaisesRegex(ValueError, 'hard RDRAM'):
            runner.validate_result(row, telemetry, 'B', expected)

    def test_crc_corruption_is_rejected_even_if_passed_is_true(self):
        row, telemetry, expected = synthetic_fixture('B')
        row['tokens'][127]['crc'] = 'ffffffff'
        with self.assertRaisesRegex(ValueError, 'token/CRC mismatch at 127'):
            runner.validate_result(row, telemetry, 'B', expected)

    def test_different_byte_traffic_is_rejected(self):
        row, telemetry, expected = synthetic_fixture('B')
        total = 255 * runner.WEIGHT_BYTES_PER_TOKEN
        telemetry = telemetry.replace(f'pi_bytes={total}', f'pi_bytes={total + 64}')
        with self.assertRaisesRegex(ValueError, 'accounting mismatch'):
            runner.validate_result(row, telemetry, 'B', expected)

    def test_synthetic_summary_keeps_memory_denominators_explicit(self):
        rows = []
        for run, arm in runner.ORDER:
            fixture, telemetry, expected = synthetic_fixture(arm)
            parsed = runner.validate_result(fixture, telemetry, arm, expected)
            parsed['ms_per_token'] = parsed['last32_ms'] = 780 if arm == 'A' else 740
            rows.append(dict(run=run, arm=arm, **parsed))
        summary = runner.summarize(rows)
        self.assertTrue(summary['acceptance_pass'])
        self.assertEqual(summary['total_extra_rdram_bytes'], 685552)
        self.assertEqual(summary['observed_peak_delta_bytes'], 685552)
        self.assertEqual(summary['saved_ms_per_extra_rdram_kB'], 40 / (685552 / 1000))
        slower = deepcopy(rows)
        slower[1]['ms_per_token'] = slower[2]['ms_per_token'] = 790
        self.assertFalse(runner.summarize(slower)['acceptance_pass'])


if __name__ == '__main__':
    unittest.main()
