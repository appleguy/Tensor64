import unittest
from verify_cache import verify_cache


def log():
    return ''.join(f'T64CACHE,SAMPLE,rep={i},base=4294967290:5,wb=10:40,in=10:50,out=10:90,inv=10:20,ok=1\n' for i in range(31)).encode()


class VerifyCacheTest(unittest.TestCase):
    def test_wrapped_baseline(self):
        x=verify_cache(log())
        self.assertEqual(x['writeback']['median'], 19)
        self.assertEqual(x['dma_to_dmem']['median'], 29)
        self.assertEqual(x['invalidate']['median'], -1)

    def test_rejects_failure_and_incomplete(self):
        for data in (log().replace(b'ok=1', b'ok=0', 1), log().replace(b'rep=0,', b'rep=1,', 1), log().replace(b'T64CACHE,', b'LOST,', 1)):
            with self.assertRaises(ValueError): verify_cache(data)


if __name__ == '__main__': unittest.main()
