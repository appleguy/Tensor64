import copy
import unittest

from codesign.tick_e2e.inventory import Quantity
from codesign.tick_e2e.spec import ArchitectureError, Spec, UnpricedService, compile_inventory, require_service_price


def fixture():
    return {
        'schema': 't64.tick.arch.v1',
        'model': {'hidden_width': 512, 'vocab_size': 16384, 'context_length': 512,
                  'groups': 5, 'layers_per_group': 2, 'visits': 2,
                  'kv_share_visits': True, 'quantization': {'format': 'g3-int4-fp16'},
                  'head': {'kind': 'rank', 'rank': 128, 'packing': 'fixture'}},
        'layers': [{'kind': 'custom', 'dimensions': {'hidden': 512, 'kv': 128,
                   'shared_ffn': 704, 'expert_ffn': 640}, 'recurrence': {},
                   'routing': {}, 'kernels': ['g3']}],
        'engram': {'implementation': 'fixture', 'geometry': {}, 'sd_layout': {}},
        'execution': {'numeric_order': 'strict', 'routing_policy': 'fixture',
                      'prefetch_policy': 'fixture', 'kernel_variants': [],
                      'ring_modes': [], 'tokenizer_mode': 'fixture',
                      'output_mode': 'fixture', 'geometry_contract': 'g3-layer-v1'},
        'storage': {'backing_assets': [], 'residence_candidates': [],
                    'transfer_buffers': [], 'pinned_runtime': [], 'layout_candidates': []},
        'hardware': {'profile_id': 'fixture', 'resource_capacities': {},
                     'rdram_policy': {}, 'rom_reserved_ranges': {}},
        'evidence': {'source_manifest': 'fixture.json',
                     'calibration_manifest': 'none', 'route_scenarios': []}}


class SpecTest(unittest.TestCase):
    def test_roundtrip_and_inventory(self):
        doc = fixture()
        spec = Spec.from_dict(doc)
        self.assertEqual(Spec.parse(spec.to_json()), spec)
        self.assertEqual(spec.model_quantity('groups').source, 'fixture.json')
        doc['model']['groups'] = 9
        self.assertEqual(spec.to_dict()['model']['groups'], 5)
        result = compile_inventory(spec)
        self.assertEqual(len(result.transfers), 20)
        self.assertEqual(sum(t.size.value for t in result.transfers), 13786880)
        novel = fixture(); novel['model']['layers_per_group'] = 3
        result = compile_inventory(Spec.from_dict(novel))
        self.assertEqual(len(result.transfers), 30)
        self.assertFalse(hasattr(result, 'duration'))

    def test_invalid_inputs(self):
        for section, field, value in [('model', 'hidden_width', 0),
                                      ('model', 'groups', True),
                                      ('evidence', 'source_manifest', '  '),
                                      ('execution', 'numeric_order', 'loose')]:
            doc = fixture(); doc[section][field] = value
            with self.subTest(section=section, field=field), self.assertRaises(ArchitectureError):
                Spec.from_dict(doc)
        with self.assertRaises(ArchitectureError):
            Spec('{}')
        with self.assertRaises(ArchitectureError):
            Spec.parse('{"schema":1,"schema":2}')
        doc = fixture(); doc['layers'][0]['dimensions']['expert_ffn'] = 0
        with self.assertRaises(ArchitectureError):
            Spec.from_dict(doc)

    def test_unknown_services_fail_closed(self):
        doc = fixture(); doc['execution']['geometry_contract'] = 'new'
        with self.assertRaises(UnpricedService) as e:
            compile_inventory(Spec.from_dict(doc))
        self.assertEqual(e.exception.code, 'UNPRICED_SERVICE')
        doc = fixture(); doc['layers'][0]['dimensions']['expert_ffn'] = 1
        with self.assertRaises(UnpricedService):
            compile_inventory(Spec.from_dict(doc))
        with self.assertRaises(UnpricedService):
            require_service_price('new', {})
        price = Quantity(1, 'cp0_tick', 'fixture', 'fixture')
        self.assertEqual(require_service_price('known', {'known': price}), price)


if __name__ == '__main__':
    unittest.main()
