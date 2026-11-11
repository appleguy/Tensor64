import json
import math
from pathlib import Path
import tempfile
import unittest
from summarize_single_reference import iter_windows, summarize


class SummaryTest(unittest.TestCase):
    def test_streaming_mass_and_decode_throughput(self):
        def head(seconds, logz):
            return {'top128': [{'logit': 0.0} for _ in range(128)], 'logZ': logz,
                    'captured_mass': 128 * math.exp(-logz), 'decode_seconds': seconds}
        windows = [{'window': 0, 'heads': [head(2, math.log(256))]},
                   {'window': 1, 'heads': [head(3, math.log(512))]}]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'result.json'
            p.write_text(json.dumps({'mode': 'single', 'windows': windows, 'positions': 2}, separators=(',', ':')))
            self.assertEqual(list(iter_windows(p, chunk_size=17)), windows)
            result = summarize(p)
            self.assertEqual(result['positions'], 2)
            self.assertEqual(result['windows'], 2)
            self.assertAlmostEqual(result['captured_mass_at_128']['mean'], .375)
            self.assertAlmostEqual(result['positions_per_decode_second'], .4)
            self.assertAlmostEqual(result['max_mass_recompute_error'], 0)
            p.write_text(p.read_text().replace('"positions":2', '"positions":3'))
            with self.assertRaisesRegex(ValueError, 'position count mismatch'): summarize(p)


if __name__ == '__main__': unittest.main()
