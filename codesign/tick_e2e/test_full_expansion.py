import unittest
from .event_ir import Event, Graph
from .full_expansion import expand_all
from .gemv_kernel import gemv
from .g3_recipe import compile_g3_reference
from .coverage import summarize
from .compiler import compile_token_graph
from .spec import Spec
from .test_compiler import supported


class FullExpansionTest(unittest.TestCase):
    def test_batch_and_fail_closed(self):
        # Source-known head geometry exercises the same batch path as a token.
        graph = gemv('token.rank_a', 128, 512)
        expanded = expand_all(graph)
        self.assertEqual(0, sum(e.operation == 'rsp_command_opaque' for e in expanded.events))
        self.assertEqual(32, sum(e.operation == 'sp_input_dma_weight' for e in expanded.events))
        self.assertFalse(expanded.complete)
        with self.assertRaisesRegex(ValueError, 'unsupported opaque'):
            expand_all(Graph((Event('unknown', 'rsp_command_opaque', (), (), 'src'),)))

    def test_full_token_all_kernel_classes(self):
        graph = compile_token_graph(Spec.from_dict(supported()), full_dma=True)
        report = summarize(graph)
        self.assertEqual(0, report['opaque_events'])
        self.assertEqual(20, report['operations']['pi_weight'])
        self.assertEqual(7680, report['operations']['rsp_attention_chunk'])
        self.assertEqual(27232, report['operations']['rsp_scaled_i4_group'])
        self.assertFalse(report['complete'])
        self.assertTrue(report['omissions'])
        with self.assertRaises(ValueError):
            compile_token_graph(Spec.from_dict(supported()), full_dma=True, expand_dma=('p00.q',))


if __name__ == '__main__':
    unittest.main()
