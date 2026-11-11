import unittest
import zlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from compare import compare, compare_sessions
from test_verify import log


class CompareTest(unittest.TestCase):
    def test_repeat_and_counter_wrap(self):
        rows = compare([log(), log()])
        self.assertEqual(len(rows), 20)
        self.assertEqual(rows[0]['median_counts'], [11, 11])
        self.assertEqual(rows[0]['paired_idle_adjusted_median_counts'], [None, None])
        self.assertTrue(all(row['delta_vs_8b_median_counts'] == [0, 0] for row in rows))
        self.assertEqual((rows[0]['sample_min_count'], rows[0]['sample_max_count']), (11, 11))

    def test_repeat_idle_controls(self):
        lines = log().splitlines(keepends=True)
        body = b''.join(line.replace(b',ok=1', b',base_start=0,base_end=6,ok=1') for line in lines[:-1])
        raw = body + f'T64DMA,DONE,samples=180,errors=0,crc32={zlib.crc32(body):08x}\n'.encode()
        rows = compare([raw, raw])
        self.assertEqual(rows[0]['idle_control_median_counts'], [6, 6])
        self.assertEqual(rows[0]['paired_idle_adjusted_median_counts'], [5, 5])

    def test_reject_bad_capture(self):
        for captures in ([log()], [log(), log()[:-1]]):
            with self.assertRaises(ValueError):
                compare(captures)

    def test_session_provenance(self):
        with TemporaryDirectory() as tmp:
            dirs = [Path(tmp) / str(i) for i in range(2)]
            for path in dirs:
                path.mkdir()
                (path / 'raw.log').write_bytes(log())
                (path / 'receipt.json').write_text(json.dumps({
                    'status': 'transcript_crc_verified', 'rom_sha256': 'a' * 64}))
            self.assertEqual(compare_sessions(dirs)['rom_sha256'], 'a' * 64)
            (dirs[1] / 'receipt.json').write_text(json.dumps({
                'status': 'transcript_crc_verified', 'rom_sha256': 'b' * 64}))
            with self.assertRaises(ValueError):
                compare_sessions(dirs)
            (dirs[1] / 'receipt.json').write_text(json.dumps({
                'status': 'failed', 'rom_sha256': 'a' * 64}))
            with self.assertRaises(ValueError):
                compare_sessions(dirs)


if __name__ == '__main__':
    unittest.main()
