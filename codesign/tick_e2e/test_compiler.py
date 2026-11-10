import unittest

from codesign.tick_e2e.compiler import compile_token_graph
from codesign.tick_e2e.spec import Spec, UnpricedService
from codesign.tick_e2e.test_spec import fixture


def supported():
    doc = fixture()
    doc['model']['head']['packing'] = 'g3-int4-fp16'
    doc['model']['context_length'] = 256
    doc['execution'].update(routing_policy='g3-trained-prior-token-v1',
                            prefetch_policy='g3-ring3-v1',
                            kernel_variants=['g3-pass26-v1'], ring_modes=['split3'],
                            tokenizer_mode='external-token-id', output_mode='t75-q6-v1')
    doc['engram']['implementation'] = 'g3-sd-v1'
    return doc


class CompilerTest(unittest.TestCase):
    def test_end_to_end_inventory_reconciliation(self):
        graph = compile_token_graph(Spec.from_dict(supported()))
        transfers = [e for e in graph.events if e.operation == 'pi_weight']
        self.assertEqual((len(transfers), sum(e.size.value for e in transfers)), (20, 13786880))
        self.assertFalse(graph.complete)
        self.assertEqual(graph, compile_token_graph(Spec.from_dict(supported())))

    def test_unsupported_implementations_fail_closed(self):
        variants = [('model', 'kv_share_visits', False),
                    ('model', 'vocab_size', 123),
                    ('model', 'context_length', 512),
                    ('execution', 'ring_modes', ['unknown']),
                    ('execution', 'routing_policy', 'unknown'),
                    ('engram', 'implementation', 'unknown')]
        for section, key, value in variants:
            doc = supported(); doc[section][key] = value
            with self.subTest(section=section, key=key), self.assertRaises(UnpricedService):
                compile_token_graph(Spec.from_dict(doc))
        with self.assertRaises(TypeError):
            compile_token_graph(supported())


if __name__ == '__main__':
    unittest.main()
