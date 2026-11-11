import threading
import unittest
from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.one_ahead import OneAhead


class TestOneAhead(unittest.TestCase):
    def test_order_and_no_extra_update(self):
        produced = []
        def source():
            for i in range(10):
                produced.append(i)
                yield i
        stream = OneAhead(source(), 3)
        self.assertEqual(list(stream), [0, 1, 2])
        self.assertEqual(produced, [0, 1, 2])

    def test_next_update_is_produced_while_consumer_works(self):
        started = threading.Event()
        release = threading.Event()
        def source():
            yield "first"
            started.set()
            if not release.wait(3):
                raise TimeoutError("test did not release producer")
            yield "second"
        stream = OneAhead(source(), 2)
        try:
            self.assertEqual(next(stream), "first")
            self.assertTrue(started.wait(3))
            release.set()
            self.assertEqual(next(stream), "second")
            with self.assertRaises(StopIteration):
                next(stream)
        finally:
            release.set()
            stream.close()

    def test_producer_error_reaches_consumer(self):
        def source():
            yield 1
            raise ValueError("bad document")
        stream = OneAhead(source(), 2)
        self.assertEqual(next(stream), 1)
        with self.assertRaisesRegex(ValueError, "bad document"):
            next(stream)
        self.assertTrue(stream.closed)


if __name__ == "__main__":
    unittest.main()
