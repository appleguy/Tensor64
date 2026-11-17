"""The timing wrapper must preserve torch.compile backend kwargs."""
import unittest
from unittest.mock import Mock, patch

from experiments.t64_quality import train_t64cs_d640 as trainer


class TimedInductorBackendTests(unittest.TestCase):
    def test_translates_compile_mode_options_with_official_inductor_adapter(self):
        graph = object()
        inputs = [object()]
        adapter = Mock(return_value="compiled")
        kwargs = {"mode": "reduce-overhead", "options": {"triton.cudagraphs": True}}
        with patch.object(trainer.torch, "_TorchCompileInductorWrapper", return_value=adapter) as wrapper:
            result = trainer._timed_inductor_backend(graph, inputs, **kwargs)
        wrapper.assert_called_once_with("reduce-overhead", kwargs["options"], None)
        adapter.assert_called_once_with(graph, inputs)
        self.assertEqual(result, "compiled")

    def test_unconfigured_compile_keeps_inductor_default(self):
        graph = object()
        inputs = [object()]
        with patch.object(trainer.torch._inductor, "compile", return_value="compiled") as compile_fn:
            result = trainer._timed_inductor_backend(graph, inputs)
        compile_fn.assert_called_once_with(graph, inputs)
        self.assertEqual(result, "compiled")


if __name__ == "__main__":
    unittest.main()
