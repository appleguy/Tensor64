import copy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from . import n1_routes as route
from .n1_keras import DEFAULT_STACK, L1

GRAPH = DEFAULT_STACK / 'evidence/v1'
PREFIX = L1 / 'cycle-12b-20261212/integrated-20261214/readiness-20261219/interface/prefix.json'

@unittest.skipUnless((GRAPH/'ctrl.keras.json').is_file(), 'local N1 graphs required')
class RouteTest(unittest.TestCase):
    def execute(self, data, arm='ctrl', capacity=160, source_format='ordered-v1'):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'routes.json'
            raw = json.dumps(data).encode()
            path.write_bytes(raw)
            return route.replay(GRAPH/(arm+'.keras.json'), path, expected_routes_sha=sha256(raw).hexdigest(),
                                capacity_bytes=capacity, expert_bytes=10, source_format=source_format)

    def test_seeded_routes_require_original_order_and_packing(self):
        data = self.fixture()
        data.pop('checkpoint_sha256')
        data.pop('provenance')
        data.update(format='n1-seeded-routes-v1', reference_sha256=route.SEEDED_REFERENCE)
        template = data['tokens'][0]
        data['tokens'] = [
            dict(template, position=i if i < 55 else i - 55, reset=i in (0, 55))
            for i in range(123)
        ] + [dict(position=0, reset=False, live=False, routes=[]) for _ in range(5)]
        # This capture is valid under the generic shape and LRU rules. Recomputing
        # its file hash cannot make fabricated rankings match the independent run.
        with self.assertRaisesRegex(ValueError, 'ordered expert IDs differ'):
            self.execute(data, source_format='seeded-v1')
        for reason, key, value in (
            ('without checkpoint', 'checkpoint_sha256', '0'*64),
            ('reference', 'reference_sha256', '0'*64),
            ('graph', 'graph_sha256', '0'*64),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, reason):
                self.execute({**data, key: value}, source_format='seeded-v1')
        data['tokens'][55]['reset'] = False
        with self.assertRaisesRegex(ValueError, 'boundaries'):
            self.execute(data, source_format='seeded-v1')

    def test_invalid_id_types_rejected_before_set_accounting(self):
        for bad in (True, [1], 1.5, '1', None):
            sample = self.fixture()
            sample['tokens'][0]['routes'][7][1] = bad
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'expert IDs'):
                self.execute(sample)

    def fixture(self, arm='ctrl'):
        graph = (GRAPH/(arm+'.keras.json')).read_bytes()
        rows = [list(range(32)) for _ in range(15)]
        token = {'position':0, 'reset':True, 'live':True, 'routes':rows}
        return {'format':'n1-ordered-routes-v1', 'graph_sha256':sha256(graph).hexdigest(), 'arm':arm,
                'checkpoint_sha256':'a'*64, 'provenance':'synthetic unit test', 'tokens':[token]}

    def test_lru_reset_and_mask(self):
        data = self.fixture()
        second = copy.deepcopy(data['tokens'][0]); second.update(position=1, reset=False)
        mask = {'position':2,'reset':False,'live':False,'routes':[]}
        third = copy.deepcopy(data['tokens'][0]); third.update(position=0, reset=True)
        data['tokens'].extend([second,mask,third])
        result = self.execute(data, capacity=5*32*10)
        self.assertEqual((result['cold_reads'],result['lru_reads'],result['resets'],result['masked_tokens']), (1440,320,2,1))
        self.assertEqual(result['lru_bytes'],3200)
        no_cache = self.execute(data, capacity=0)
        self.assertEqual(no_cache['cold_reads'], no_cache['lru_reads'])

    def test_reject_bad_inputs(self):
        for kind in ('duplicate','anchor','reset','digest','masked'):
            data = self.fixture('keep8')
            if kind == 'duplicate': data['tokens'][0]['routes'][0][1] = 0
            if kind == 'anchor': data['tokens'][0]['routes'][5][0] = 40
            if kind == 'reset': data['tokens'][0]['reset'] = False
            if kind == 'digest': data['graph_sha256'] = 'b'*64
            if kind == 'masked': data['tokens'][0]['live'] = False
            with self.subTest(kind=kind), self.assertRaises(ValueError): self.execute(data,'keep8')

    def test_flux_npz_integrity_and_boundaries(self):
        import io
        import numpy as np
        ids = np.tile(np.arange(32, dtype=np.int16), (15,4,1))
        buf = io.BytesIO()
        digest = sha256(ids.tobytes()).hexdigest()
        np.savez_compressed(buf, ids=ids, reset=np.array([1,0,1,0],dtype=bool),
                            doc_id=np.array([0,0,1,1],dtype=np.int32),
                            token_id=np.zeros(4,dtype=np.int32), export_hash=np.array(digest))
        meta = {'geometry':{'experts':256,'topk':32,'passes':3,'sites':15,'expert_hidden':64,'shared_ffn':128,'expert_form':'hybrid','pregate':True},
                'mode':'float','tokens':4,'width':2,'rows':2,'progress':[0,42],
                'set_sha256':'b'*64,'ckpt_sha256':'c'*64,'export_hash_sha256':digest}
        with tempfile.TemporaryDirectory() as tmp:
            path, mp = Path(tmp)/'r.npz', Path(tmp)/'meta.json'
            path.write_bytes(buf.getvalue()); mp.write_text(json.dumps(meta))
            result = route.replay(GRAPH/'ctrl.keras.json',path, expected_routes_sha=sha256(path.read_bytes()).hexdigest(),
                capacity_bytes=1600,expert_bytes=10,source_format='flux-npz',meta_path=mp,expected_meta_sha=sha256(mp.read_bytes()).hexdigest())
            self.assertEqual((result['live_tokens'],result['resets'],result['lru_reads']), (4,2,320))
            self.assertEqual(result['same_site_adjacent_token_pairs'],30)
            self.assertIn('unverified',result['provenance']['graph_binding'])
            with self.assertRaisesRegex(ValueError, 'metadata SHA mismatch'):
                route.replay(GRAPH/'ctrl.keras.json',path, expected_routes_sha=sha256(path.read_bytes()).hexdigest(),
                    capacity_bytes=1,expert_bytes=1,source_format='flux-npz',meta_path=mp,expected_meta_sha='0'*64)

    def test_real_flux_capture_when_available(self):
        root = DEFAULT_STACK / 'proof/run/route-inputs'
        path = root / 'capture-doc512-fulldoc.npz'
        meta = root / 'capture-doc512-fulldoc.npz.meta.json'
        if not path.is_file() or not meta.is_file():
            self.skipTest('staged Flux capture unavailable')
        result = route.replay(GRAPH/'ctrl.keras.json', path,
             expected_routes_sha='2cf513bdccba493dc9bd1d5ddb6520a26e64a35283ce88c310b06115805c3cba',
             source_format='flux-npz', meta_path=meta,
             expected_meta_sha='b3a412262d19e87857d8ada27b89ca48771fcd27e15bfd2f7627c62d7eb397d2',
             capacity_bytes=320*41280, expert_bytes=41280)
        self.assertEqual((result['live_tokens'],result['resets'],result['cold_reads'],result['lru_reads']), (512,1,245760,37667))
        self.assertIn('unverified',result['provenance']['graph_binding'])

    @unittest.skipUnless(PREFIX.is_file(), 'project prefix capture unavailable')
    def test_actual_prefix(self):
        digest = sha256(PREFIX.read_bytes()).hexdigest()
        result = route.replay(GRAPH/'ctrl.keras.json', PREFIX, expected_routes_sha=digest,
                              source_format='prefix', capacity_bytes=8192, expert_bytes=64)
        self.assertEqual((result['live_tokens'],result['cold_reads'],result['resets']), (4,1920,1))
        self.assertIn('unverified', result['provenance']['graph_binding'])

if __name__ == '__main__':
    unittest.main()
