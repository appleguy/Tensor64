import unittest
import zlib
from verify_crc import verify_crc


def valid():
    body=b'T64COORD,BOOT\nT64CACHE,SAMPLE,ok=1\nT64IRQ,SAMPLE,ok=1\n'
    return body+f'T64COORD,DONE,errors=0,crc32={zlib.crc32(body):08x}\n'.encode()


class CRCtest(unittest.TestCase):
    def test_valid(self): verify_crc(valid())
    def test_invalid(self):
        for data in (valid().replace(b'ok=1',b'ok=0',1), valid().replace(b'T64IRQ,',b'OTHER,',1), valid()[:-1]):
            with self.assertRaises(ValueError): verify_crc(data)


if __name__ == '__main__': unittest.main()
