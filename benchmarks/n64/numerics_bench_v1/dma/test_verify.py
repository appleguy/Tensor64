import unittest
import zlib
from verify import verify


def log():
    lines=[b'T64DMA,START,reps=9,sizes=10\n']
    for seq in range(180):
        lines.append(f'T64DMA,SAMPLE,seq={seq},rep={seq//20},size={8<<((seq%20)//2)},dir={seq%2},start=4294967290,end=5,ok=1\n'.encode())
    return b''.join(lines)+f'T64DMA,DONE,samples=180,errors=0,crc32={zlib.crc32(b"".join(lines)):08x}\n'.encode()


class VerifyTest(unittest.TestCase):
    def test_wrap(self):
        rows=verify(log()); self.assertEqual(len(rows),20); self.assertTrue(all(x['median_count']==11 for x in rows))
    def test_baseline_wrap(self):
        lines = log().splitlines(keepends=True)
        body = b''.join(line.replace(b',ok=1', b',base_start=4294967294,base_end=4,ok=1') for line in lines[:-1])
        raw = body + f'T64DMA,DONE,samples=180,errors=0,crc32={zlib.crc32(body):08x}\n'.encode()
        self.assertTrue(all(r['baseline_samples'] == [6] * 9 and r['paired_idle_adjusted_median_count'] == 5 for r in verify(raw)))
        mixed = body.replace(b',base_start=4294967294,base_end=4', b'', 1)
        mixed += f'T64DMA,DONE,samples=180,errors=0,crc32={zlib.crc32(mixed):08x}\n'.encode()
        with self.assertRaises(ValueError): verify(mixed)

    def test_corruption(self):
        raw=log()
        for data in (raw.replace(b'ok=1',b'ok=0',1),raw.replace(b'seq=0',b'seq=1',1),raw[:-1],raw.replace(b'T64DMA,SAMPLE',b'LOST,SAMPLE',1)):
            with self.assertRaises(ValueError): verify(data)


if __name__=='__main__': unittest.main()
