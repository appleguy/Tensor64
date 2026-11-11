import unittest,zlib
from verify import verify

def capture(loop_sum=51200000, loop_wraps=38):
    body=b"T64CYCLE,START,tv=1,wraps=121,vi_start=0,vi_end=93843844,vi_last=2\n"
    body+=f"T64CYCLE,LOOP,iterations=100000,sum={loop_sum},start=0,end=30000000,wraps={loop_wraps}\n".encode()
    body+=b"".join(f"T64CYCLE,SAMPLE,seq={i},start=4294967200,end=164,value=512,short_start=0,short_end=132,short_value=256\n".encode() for i in range(11))
    return body+f"T64CYCLE,DONE,rows=11,crc32={zlib.crc32(body):08x}\n".encode()

class TestVerify(unittest.TestCase):
    def test_wrap(self):
        r=verify(capture());self.assertEqual(r["add_stream_count_ticks"],[260]*11)
    def test_corrupt(self):
        with self.assertRaises(ValueError):verify(capture().replace(b"value=512",b"value=511",1))
    def test_bad_loop_total(self):
        # crc recomputed in capture() so only the loop-total guard can reject
        with self.assertRaises(ValueError):verify(capture(loop_sum=51200001))
    def test_loop_wraps_below(self):
        with self.assertRaises(ValueError):verify(capture(loop_wraps=1))
    def test_loop_wraps_above(self):
        with self.assertRaises(ValueError):verify(capture(loop_wraps=201))
