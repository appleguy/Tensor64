import ctypes
import unittest

import torch
from audit_integer_sigmoid_checkpoint_v2 import install_sigmoid


class Memory:
    def forward(self, x):
        return torch.sigmoid(x)


class Model:
    def __init__(self):
        self.engram = Memory()


class HookTest(unittest.TestCase):
    def test_scoped_and_restored(self):
        model = Model()
        original = torch.sigmoid
        def half(bits, out):
            ctypes.cast(out, ctypes.POINTER(ctypes.c_uint32))[0] = 0x3f000000
            return 0
        observations = []
        install_sigmoid(model, half, observations)
        result = model.engram.forward(torch.tensor([[0.0], [1.0]]))
        self.assertTrue(torch.equal(result, torch.full((2, 1), 0.5)))
        self.assertEqual(len(observations), 1)
        self.assertIs(torch.sigmoid, original)
        with self.assertRaises(ValueError):
            model.engram.forward(torch.tensor([[1.0, 2.0]]))
        self.assertIs(torch.sigmoid, original)


if __name__ == '__main__':
    unittest.main()
