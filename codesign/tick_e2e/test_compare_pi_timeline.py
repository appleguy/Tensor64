import unittest
from unittest.mock import patch

from . import token_sequence
from .compare_pi_timeline import _replay_structure, idle_gaps, physical_phases
from .event_ir import Event, Graph


class PhysicalPiTimelineTest(unittest.TestCase):
    def test_token127_capture_has_one_compute_startup_gap(self):
        rows, token_ms = physical_phases()
        self.assertEqual(len(rows), 20)
        self.assertAlmostEqual(sum(e - s for *_, s, e in rows), 714.309, places=2)
        self.assertEqual([g[1] for g in idle_gaps(rows)], [44.38])
        self.assertAlmostEqual(token_ms, 783.7048, places=3)


class ReplayTopologyTest(unittest.TestCase):
    def test_reuses_one_validated_structure_without_leaking_optional_stamps(self):
        unpriced = Graph((Event('t0.token.sd_usb', 'sd_usb', (), ('cpu',), 'test', 'g3.token.sd_usb'),))
        _replay_structure.cache_clear()
        self.addCleanup(_replay_structure.cache_clear)
        with patch.object(token_sequence, 'compile_sequence', return_value=unpriced) as compile_:
            base, stamped, schedule = _replay_structure(False, None, True)
            self.assertEqual([e.id for e in base], ['token.sd_usb'])
            self.assertEqual([e.id for e in stamped.events], ['t0.token.sd_token_start', 't0.token.sd_usb'])
            self.assertFalse(stamped.complete)
            self.assertTrue(schedule.complete)
            self.assertIs(schedule.events, stamped.events)
            self.assertIs(_replay_structure(False, None, True)[2], schedule)
            compile_.assert_called_once()
            self.assertIs(_replay_structure(False, None, False)[1], unpriced)
            self.assertEqual(compile_.call_count, 2)
            self.assertEqual(_replay_structure.cache_info().currsize, 1)


if __name__ == '__main__':
    unittest.main()
