import unittest

from experiments.t64_quality.sdpa_override import apply_sdpa_override, parse_sdpa_override


class FakeCUDA:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        if name.startswith("enable_") and name.endswith("_sdp"):
            return lambda enabled: self.calls.append((name, enabled))
        raise AttributeError(name)


class TestSDPAOverride(unittest.TestCase):
    def test_unset_and_default_are_noops(self):
        cuda = FakeCUDA()
        for value in (None, "default"):
            self.assertIsNone(apply_sdpa_override(value, cuda))
        self.assertEqual(cuda.calls, [])

    def test_backend_is_exclusive(self):
        for value, suffix in (("flash", "flash"), ("efficient", "mem_efficient"),
                              ("math", "math"), ("cudnn", "cudnn")):
            cuda = FakeCUDA()
            self.assertEqual(apply_sdpa_override(value, cuda), value)
            self.assertEqual(len(cuda.calls), 4)
            self.assertEqual([n for n, enabled in cuda.calls if enabled], ["enable_" + suffix + "_sdp"])

    def test_invalid_and_unsupported_fail_before_mutation(self):
        for value in ("", "auto", "FLASH", "mem_efficient"):
            with self.assertRaises(ValueError):
                parse_sdpa_override(value)
        class OldCUDA(FakeCUDA):
            def __getattr__(self, name):
                if name == "enable_cudnn_sdp":
                    raise AttributeError(name)
                return super().__getattr__(name)
        cuda = OldCUDA()
        with self.assertRaises(ValueError):
            apply_sdpa_override("cudnn", cuda)
        self.assertEqual(cuda.calls, [])


if __name__ == "__main__":
    unittest.main()
