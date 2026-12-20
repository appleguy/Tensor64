"""Offline ordered expert-ID cache accounting, not a timing simulator."""
import argparse
import io
from collections import OrderedDict
from hashlib import sha256
import json
from pathlib import Path
import re
import struct

from .n1_keras import DEFAULT_STACK, reader

SEEDED_REFERENCE = '4f83c6976849d6e1b4ae134a12c21fa1d03dc38c5f3ecbc1425572dd1ffb8e22'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def parse(raw):
    def unique(pairs):
        out = {}
        for key, value in pairs:
            require(key not in out, 'duplicate JSON key')
            out[key] = value
        return out
    def bad(value):
        raise ValueError('nonfinite JSON number')
    return json.loads(raw, object_pairs_hook=unique, parse_constant=bad)


def _seeded(data, stack, arm, graph_sha):
    """Verify the ordered routing decisions against the independent CPU parity receipt."""
    require(isinstance(data, dict) and set(data) == {
        'format', 'arm', 'graph_sha256', 'reference_sha256', 'tokens'
    }, 'expected seeded route metadata without checkpoint claims')
    require(data['format'] == 'n1-seeded-routes-v1' and data['arm'] == arm
            and data['graph_sha256'] == graph_sha, 'seeded graph or arm mismatch')
    report = (Path(stack) / 'evidence/v1/report.json').read_bytes()
    require(sha256(report).hexdigest() == SEEDED_REFERENCE == data['reference_sha256'],
            'wrong seeded CPU reference')
    saved = parse(report)['arms'][arm]
    forward = saved['forward']
    require(forward['graph_sha'] == saved['graph_sha'] == graph_sha
            and forward['engines'] == ['reference', 'fx', 'keras']
            and forward['mask'] == [55, 68, 5] and forward['routes'] == 59040,
            'wrong reference graph, engines or packed geometry')
    records = data['tokens']
    require(isinstance(records, list) and len(records) == 128, 'expected one 128-token reference row')
    for i, rec in enumerate(records):
        position = i if i < 55 else i - 55 if i < 123 else 0
        require(isinstance(rec, dict) and set(rec) == {'live', 'reset', 'position', 'routes'}
                and rec['live'] is (i < 123) and rec['reset'] is (i in (0, 55))
                and type(rec['position']) is int and rec['position'] == position,
                'seeded row boundaries disagree with CPU reference')
    provenance = {
        'kind': 'seeded-v1', 'reference_sha256': SEEDED_REFERENCE,
        'ordered_experts_sha256': forward['equal_hashes']['ordered_experts'],
        'graph_binding': 'Verified graph, ordered expert IDs and mask against the frozen CPU receipt.',
        'weights': 'Seeded full-size model. No trained checkpoint or console execution.',
    }
    return records, provenance


def replay(graph_path, route_path, *, expected_routes_sha, capacity_bytes, expert_bytes,
           source_format='ordered-v1', mode='int', stack=DEFAULT_STACK, meta_path=None, expected_meta_sha=None):
    """Count hypothetical expert objects, identified by (shared core, expert ID)."""
    require(type(capacity_bytes) is int and capacity_bytes >= 0, 'invalid cache capacity')
    require(type(expert_bytes) is int and expert_bytes > 0, 'invalid expert byte cost')
    require(re.fullmatch(r'[0-9a-f]{64}', expected_routes_sha) is not None, 'route SHA must be lowercase SHA-256')
    graph = Path(graph_path).read_bytes()
    graph_sha = sha256(graph).hexdigest()
    route_bytes = Path(route_path).read_bytes()
    route_sha = sha256(route_bytes).hexdigest()
    require(route_sha == expected_routes_sha, 'route file SHA mismatch')
    data = None if source_format == 'flux-npz' else parse(route_bytes)
    with reader(stack) as adapter:
        arm = adapter.arm_of(graph.decode('utf-8'))
        calls = adapter.read(graph.decode('utf-8'))
    sites = [(c.layer, c.visit) for c in calls[1:-1]]
    require(sites == [('core_'+r, v) for v in range(3) for r in 'ABCDE'], 'invalid graph visits')
    if source_format == 'flux-npz':
        import numpy as np
        require(arm == 'ctrl' and meta_path is not None and isinstance(expected_meta_sha, str) and re.fullmatch(r'[0-9a-f]{64}', expected_meta_sha), 'Flux capture needs control graph and metadata SHA')
        meta_bytes = Path(meta_path).read_bytes()
        require(sha256(meta_bytes).hexdigest() == expected_meta_sha, 'metadata SHA mismatch')
        meta = parse(meta_bytes)
        geom = meta['geometry']
        require(meta['mode'] == 'float' and all(geom.get(k) == v for k,v in {'experts':256,'topk':32,'passes':3,'sites':15,'expert_hidden':64,'shared_ffn':128,'expert_form':'hybrid','pregate':True}.items()), 'unsupported capture geometry')
        require(re.fullmatch(r'[0-9a-f]{64}', meta.get('ckpt_sha256','')) is not None and re.fullmatch(r'[0-9a-f]{64}', meta.get('set_sha256','')) is not None, 'missing capture provenance')
        with np.load(io.BytesIO(route_bytes), allow_pickle=False) as archive:
            require(set(archive.files) == {'ids','reset','doc_id','token_id','export_hash'}, 'unexpected capture arrays')
            ids, reset, docs, tokens = (archive[k] for k in ('ids','reset','doc_id','token_id'))
            n = len(tokens)
            require(ids.shape == (15,n,32) and ids.dtype == np.dtype('int16') and reset.shape == docs.shape == tokens.shape == (n,) and reset.dtype == np.dtype('bool') and docs.dtype == tokens.dtype == np.dtype('int32') and n == meta['tokens'] and n > 0, 'invalid capture shapes or types')
            digest = sha256(ids.tobytes(order='C')).hexdigest()
            require(archive['export_hash'].shape == () and str(archive['export_hash'].item()) == meta['export_hash_sha256'] == digest, 'ordered IDs export hash mismatch')
            require(bool(reset[0]) and all(bool(reset[i]) == (docs[i] != docs[i-1]) for i in range(1,n)), 'reset/document boundary mismatch')
            require(meta['width'] > 0 and meta['rows'] * meta['width'] == n and int(reset.sum()) == meta['rows'], 'unexpected document geometry')
            records = []
            position = 0
            for i in range(n):
                if reset[i]: position = 0
                elif position + 1 < meta['width']: position += 1
                else: raise ValueError('document longer than declared width')
                records.append(dict(position=position, reset=bool(reset[i]), live=True, routes=ids[:,i,:].tolist()))
        provenance = {'kind':'flux-npz', 'metadata_sha256':expected_meta_sha, 'checkpoint_sha256':meta['ckpt_sha256'], 'input_sha256':meta['set_sha256'], 'export_hash_sha256':digest, 'graph_binding':'unverified: capture does not record Keras graph hash', 'mask':'capture has no mask array; all exported tokens treated as live', 'capture_mode':'float', 'checkpoint_step':meta['progress'][1]}
    elif source_format == 'prefix':
        require(arm == 'ctrl' and mode in ('int', 'rsp'), 'prefix fixture is a control-only capture')
        require(data.get('checkpoint_step') == 4096 and re.fullmatch(r'[0-9a-f]{64}', data.get('weights_sha256','')) is not None, 'invalid prefix provenance')
        selected = [x for x in data['stimuli'] if x.get('mode') == mode and len(x['ids']) <= 4]
        require(len(selected) == 4 and [len(x['ids']) for x in selected] == [1,2,3,4], 'need consecutive prefixes 1–4')
        require(all(x.get('hx') == 7 and x['ids'] == selected[-1]['ids'][:i+1] for i,x in enumerate(selected)), 'prefix sequence or kernel mismatch')
        records = [dict(position=i, reset=(i==0), live=True, routes=x['last_routes']) for i,x in enumerate(selected)]
        provenance = {'kind':'project-prefix', 'classification':data.get('classification'),
                      'checkpoint_sha256':data['weights_sha256'], 'mode':mode, 'hx':7,
                      'reference_sha256':data.get('reference_sha256'), 'patched_sha256':data.get('patched_sha256'),
                      'mask_and_reset':'inferred from verify_prefix.py: all live, one reset; not stored per token',
                      'graph_binding':'unverified: source does not record graph hash',
                      'missing':'only last-token routes for prefixes 1–4; prefix 8 has a gap'}
    elif source_format == 'seeded-v1':
        records, provenance = _seeded(data, stack, arm, graph_sha)
    elif source_format == 'ordered-v1':
        require(data.get('format') == 'n1-ordered-routes-v1' and data.get('graph_sha256') == graph_sha and data.get('arm') == arm, 'capture graph or arm mismatch')
        require(re.fullmatch(r'[0-9a-f]{64}', data.get('checkpoint_sha256','')) is not None, 'checkpoint SHA required')
        require(isinstance(data.get('provenance'), str) and data['provenance'].strip(), 'capture provenance required')
        records = data['tokens']
        provenance = {'kind':'ordered-v1', 'checkpoint_sha256':data['checkpoint_sha256'],
                      'description':data['provenance'], 'graph_binding':'capture-declared; not independently attested'}
    else:
        raise ValueError('unsupported source format')
    require(isinstance(records,list) and len(records)>0, 'empty token sequence')
    cache = OrderedDict()
    current = None
    live_tokens = resets = 0
    cold_reads = lru_reads = 0
    previous_routes = None
    cross_shared = cross_pairs = pass_shared = pass_pairs = 0
    for record in records:
        reset, live, position = record['reset'], record['live'], record['position']
        require(type(reset) is bool and type(live) is bool and type(position) is int and position >= 0, 'invalid token metadata')
        if reset:
            require(live and position == 0, 'reset requires live position zero')
            cache.clear(); current = 0; resets += 1; previous_routes = None
        else:
            require(current is not None and (not live or position == current + 1), 'missing reset or nonconsecutive position')
            if live:
                current = position
        routes = record['routes']
        if not live:
            require(routes == [], 'masked tokens cannot contain routes')
            continue
        require(isinstance(routes,list) and len(routes)==15, 'expected 15 ordered visits')
        for ids in routes:
            require(isinstance(ids, list) and len(ids) == 32
                    and all(type(x) is int and 0 <= x < 256 for x in ids)
                    and len(set(ids)) == 32, 'invalid ordered expert IDs')
        anchors = {}
        if previous_routes is not None:
            cross_shared += sum(len(set(a) & set(b)) for a,b in zip(previous_routes,routes))
            cross_pairs += 15
        for v in (1,2):
            for layer in range(5):
                pass_shared += len(set(routes[layer]) & set(routes[v*5+layer]))
                pass_pairs += 1
        for (layer, visit), ids in zip(sites, routes):
            if arm == 'keep8':
                if visit == 0:
                    anchors[layer] = ids[:8]
                else:
                    require(ids[:8] == anchors[layer], 'KEEP8 anchor mismatch')
            for expert in ids:
                key = (layer, expert)
                cold_reads += 1
                if key in cache:
                    cache.move_to_end(key)
                else:
                    lru_reads += 1
                    if expert_bytes <= capacity_bytes:
                        while (len(cache)+1)*expert_bytes > capacity_bytes:
                            cache.popitem(last=False)
                        cache[key] = None
        previous_routes = routes
        live_tokens += 1
    if source_format == 'seeded-v1':
        # reference.py hashes the contiguous int64 tensor as [site, live token, rank].
        ordered = sha256()
        for site in range(15):
            for row in records:
                if row['live']:
                    ordered.update(struct.pack('<32q', *row['routes'][site]))
        require(ordered.hexdigest() == provenance['ordered_experts_sha256'],
                'seeded ordered expert IDs differ from CPU reference')
    return {'format':'n1-route-accounting-v1', 'graph_sha256':graph_sha, 'route_sha256':route_sha,
            'arm':arm, 'provenance':provenance, 'live_tokens':live_tokens, 'masked_tokens':len(records)-live_tokens,
            'resets':resets, 'visits_per_token':15, 'experts_per_visit':32,
            'capacity_bytes':capacity_bytes, 'assumed_expert_bytes':expert_bytes,
            'cold_reads':cold_reads, 'cold_bytes':cold_reads*expert_bytes,
            'lru_reads':lru_reads, 'lru_bytes':lru_reads*expert_bytes,
            'same_site_adjacent_token_shared_ids':cross_shared, 'same_site_adjacent_token_pairs':cross_pairs,
            'first_to_later_pass_shared_ids':pass_shared, 'first_to_later_pass_pairs':pass_pairs,
            'qualification':'Hypothetical object reads only. No timing, transfer layout, weights, overlap or speedup measured.',
            'missing':['expert weight payloads and packed object layout','physical cache policy and transfer costs']}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('graph', type=Path)
    p.add_argument('routes', type=Path)
    p.add_argument('--routes-sha256', required=True)
    p.add_argument('--capacity-bytes', type=int, required=True)
    p.add_argument('--expert-bytes', type=int, required=True)
    p.add_argument('--source-format', choices=('ordered-v1','seeded-v1','prefix','flux-npz'), default='ordered-v1')
    p.add_argument('--mode', choices=('int','rsp'), default='int')
    p.add_argument('--stack', type=Path, default=DEFAULT_STACK)
    p.add_argument('--metadata', type=Path)
    p.add_argument('--metadata-sha256')
    args = p.parse_args(argv)
    result = replay(args.graph, args.routes, expected_routes_sha=args.routes_sha256,
                    capacity_bytes=args.capacity_bytes, expert_bytes=args.expert_bytes,
                    source_format=args.source_format, mode=args.mode, stack=args.stack, meta_path=args.metadata, expected_meta_sha=args.metadata_sha256)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
