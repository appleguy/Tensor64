import unittest
import zlib
from analyze_pair import analyze
from test_verify_pair import capture


class AnalyzeTest(unittest.TestCase):
    def test_equal_intervals_and_wrap(self):
        result=analyze(capture())
        self.assertEqual(len(result),6)
        for value in result.values():
            self.assertEqual(value['adjacent_minus_separated_count'],[0]*7)
            self.assertEqual(value['range_count'],[0,0])
    def test_paired_deltas_and_valid_crc(self):
        raw=capture(); body=raw[:raw.rfind(b'T64VU,DONE,')]
        body=body.replace(b'role=0,start=4294967290,end=10',b'role=0,start=4294967290,end=15',1)
        raw=body+f'T64VU,DONE,rows=84,errors=0,crc32={zlib.crc32(body):08x}\n'.encode()
        value=next(iter(analyze(raw).values()))
        self.assertEqual(value['adjacent_minus_separated_count'],[5,0,0,0,0,0,0])
        self.assertEqual(value['median_count'],0)
        self.assertEqual(value['range_count'],[0,5])
    def test_reject_unverified(self):
        with self.assertRaises(ValueError): analyze(capture()[:-1])


if __name__=='__main__': unittest.main()
