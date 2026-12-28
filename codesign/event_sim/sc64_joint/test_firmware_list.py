"""The list must publish exactly the expected page after a valid join."""
import unittest

from .firmware_list import parse, verify


def command():
    return dict(case=63,slot=1,lba=205,sectors=25,old_lba=1,old_sectors=204,
                delay=800,done=6000,started=800,ended=9000,pi_ticks=5080,
                acks=6400,stores=6400,rx=12800,pause=0,peak=80,visits=800,
                under=6208,debt=104,fill=16,first_rx=201,first_write=410,
                last_write=5980,setup=651,poll=9000,returned=9218,head=0)


class ListTest(unittest.TestCase):
    expected=[63,1,205,25,1,204,800]

    def test_wrap_and_join(self):
        verify(command(),1,self.expected)
        for key,value in (("head",63),("slot",0),("poll",6000),("last_write",6001),
                          ("returned",9000),("done",5978),("acks",6399),("started",810)):
            with self.subTest(key=key):
                row=command()
                row[key]=value
                with self.assertRaises(ValueError):
                    verify(row,1,self.expected)

    def test_unshared(self):
        plain=dict(command(),fill=0,under=0,visits=6400)
        verify(plain,0,self.expected)
        with self.assertRaisesRegex(ValueError,"grant"):
            verify(plain,1,self.expected)
        with self.assertRaisesRegex(ValueError,"grant"):
            verify(command(),0,self.expected)

    def test_serial_disjoint(self):
        row=dict(command(),pi_ticks=0,under=0,started=9320,ended=10000,delay=-1)
        verify(row,1,self.expected[:-1]+[-1])
        with self.assertRaisesRegex(ValueError,"serial"):
            verify(dict(row,started=9217),1,self.expected[:-1]+[-1])

    def test_reject_truncated(self):
        for text in ("FW_OK,25462,4,10,5,0","%Error","MODEL fifo overflow"):
            with self.assertRaises(ValueError):
                parse([{}],text,25462,1)
