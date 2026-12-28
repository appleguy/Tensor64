"""Offline checks for the whole-band ordinary-SD answer envelope."""
import unittest
from scripts import tinybrain_answer_log as answer
from scripts.test_tinybrain_answer import receipt


class WholeBandAnswer(unittest.TestCase):
    def test_valid_and_rejected_envelopes(self):
        rows = [r.replace('TBA,', 'TBAQ,').replace('tbans28', 'tbaq28') for r in receipt()]
        observed = answer.verify_q4(rows)
        self.assertTrue(observed['completed_sd_answer'])
        self.assertTrue(observed['reference']['bytes_equal'])
        self.assertTrue(observed['terminal'].startswith('TBAQ,END,'))
        for bad in (rows[0].replace('tbaq28', 'tbans28'), rows[-1].replace('restored=1', 'restored=0')):
            altered = rows.copy()
            altered[0 if 'BOOT' in bad else -1] = bad
            with self.assertRaises(ValueError):
                answer.verify_q4(altered)


if __name__ == '__main__':
    unittest.main()
