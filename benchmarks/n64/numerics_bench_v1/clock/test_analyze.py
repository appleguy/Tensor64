import unittest,zlib
from analyze import analyze


def capture():
    lines=[b'T64CLOCK,START,samples=21,prid=00000b22\n']
    for i in range(21):lines.append(f'T64CLOCK,SAMPLE,seq={i},count={(4290000000+i*23000000)&0xffffffff}\n'.encode())
    b=b''.join(lines);return b+f'T64CLOCK,DONE,rows=21,crc32={zlib.crc32(b):08x}\n'.encode()


class AnalyzeTest(unittest.TestCase):
    def test_rate_wrap(self):
        r=analyze(capture(),[i*500000000 for i in range(21)])
        self.assertEqual(r['count_hz_ols'],46000000);self.assertEqual(r['count_hz_spans'],[46000000]*3)
    def test_arrival_jitter_and_batching_reported(self):
        a=[i*500000000 for i in range(21)]
        a[5]=a[4]
        r=analyze(capture(),a)
        self.assertEqual(r['adjacent_samples_with_identical_timestamp'],1)
        self.assertEqual(r['arrival_gap_ms_range'],[0.0,1000.0])
        self.assertGreater(r['max_abs_fit_residual_ns'],0)

    def test_bad_capture_or_arrivals(self):
        for raw,a in ((capture()[:-1],[i*500000000 for i in range(21)]),(capture(),[0]*21),(capture(),[1]*20)):
            with self.assertRaises(ValueError):analyze(raw,a)


if __name__=='__main__':unittest.main()
