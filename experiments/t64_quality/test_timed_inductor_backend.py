"""The timing wrapper must preserve torch.compile backend kwargs."""
import unittest
from unittest.mock import Mock, patch

from experiments.t64_quality import train_t64cs_d640 as trainer


class TimedInductorBackendTests(unittest.TestCase):
    def test_forwards_mode_and_options_to_registered_inductor_backend(self):
        graph = object()
        inputs = [object()]
        compiled = Mock(return_value="compiled")
        kwargs = {"mode": "reduce-overhead", "options": {"triton.cudagraphs": True}}
        with patch("torch._dynamo.backends.registry.lookup_backend", return_value=compiled) as lookup:
            result = trainer._timed_inductor_backend(graph, inputs, **kwargs)
        lookup.assert_called_once_with("inductor")
        compiled.assert_called_once_with(graph, inputs, **kwargs)
        self.assertEqual(result, "compiled")


if __name__ == "__main__":
    unittest.main()
