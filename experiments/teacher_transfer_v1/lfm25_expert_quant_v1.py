#!/usr/bin/env python3
"""Expert-aware exact-Base LFM2.5 quantization pilot; HOST / UNCLEAN.

CPU-only artifact inspection and professional published-quant selection. Never
loads a model for inference, obtains GPU admission, or invokes a quantizer.
GGUF extraction uses the pinned runtime's gguf-py and NumPy. All other modes
use only the Python standard library. Reuse the existing SCO-265 scorer.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
import sys

SCHEMA = 'tensor64.lfm25.expert_quant.v1'
REVISION = '1a24df163920a4744a95373d178d790b72a9bb2f'
SOURCES = {
    'LiquidAI/LFM2.5-8B-A1B-Base': {
        'revision': '6cfb83b04b0f0f12a64cb38ab553275d3ffe95d8',
        'weights_sha256': '9a57e48f4f70c56d4a2c7718de5cd89bee5c0402ee74b4e5da3ec519192b5c77',
        'bf16_sha256': '626ac79178f157c00014691abda002ab83a8523ed5a9aad974fac2555408ad6e',
        'public_q4_sha256': '304496159b83de5b300daa94283f8f1c145d69785aaa1994a4957ec734f653ec',
        'imatrix_sha256': '3f9d1c7b70b54b860ccf41d5dbb1070de5cbcefcbbeed93e877c2c8b75236538',
    },

}
# GGML layout, bytes/block (not nominal bits): aligned per GGUF tensor row.
BLOCK_BYTES = {'F32': (1, 4), 'F16': (1, 2), 'BF16': (1, 2),
               'Q4_K': (256, 144), 'Q5_K': (256, 176),
               'Q6_K': (256, 210), 'Q8_0': (32, 34)}
EXPERT = re.compile(r'^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$')
SHA_RE = re.compile(r'^[0-9a-f]{64}$')


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_json(path):
    with Path(path).open(encoding='utf-8-sig') as stream:
        return json.load(stream)


def write_new(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def validate_source(provenance):
    name = provenance.get('source_model')
    if name not in SOURCES:
        raise ValueError('only explicit pinned LFM2.5 Base source models are accepted')
    expected = SOURCES[name]
    if provenance.get('source_revision') != expected['revision']:
        raise ValueError('source revision mismatch')
    if 'weights_sha256' in expected and provenance.get('source_safetensors_sha256') != expected['weights_sha256']:
        raise ValueError('source weight hash mismatch')
    reference = provenance.get('cpu_generated_same_source_reference', {})
    if reference.get('sha256') != expected['bf16_sha256']:
        raise ValueError('Base BF16 artifact lineage mismatch')
    return name


def tensor_bytes(shape, dtype):
    if dtype not in BLOCK_BYTES or not shape or any(int(v) <= 0 for v in shape):
        raise ValueError('unsupported tensor layout or dtype')
    block, nbytes = BLOCK_BYTES[dtype]
    if int(shape[0]) % block:
        raise ValueError('quantization block does not divide tensor row')
    return math.prod(int(x) for x in shape) // block * nbytes


def coverage_entry(name, counts, sums, shape):
    """counts and sums follow llama.cpp GGUF imatrix normalization per expert.

    counts are accumulated token-expert observations, NOT independent samples,
    inference importance, output sensitivity, or a clean-data assertion.
    """
    counts = [float(x) for x in counts]
    sums = [float(x) for x in sums]
    if not counts or any(not math.isfinite(x) or x < 0 for x in counts + sums):
        raise ValueError('nonfinite/negative/missing imatrix statistics')
    expert = EXPERT.fullmatch(name)
    expected = int(shape[2]) if expert and len(shape) == 3 else 1
    if len(counts) != expected or len(sums) != int(shape[0]) * expected:
        raise ValueError('imatrix expert/input width inconsistent with Base tensor')
    width = int(shape[0])
    zero = [i for i, c in enumerate(counts) if c == 0]
    positive = [c for c in counts if c > 0]
    median = statistics.median(positive) if positive else None
    experts = []
    for i, count in enumerate(counts):
        values = sums[i * width:(i + 1) * width]
        if count == 0 and any(v != 0 for v in values):
            raise ValueError('zero-count expert has nonzero accumulated activation')
        experts.append({'expert_id': i, 'count': count,
                        'count_relative_to_positive_median': count / median if median else None,
                        'mean_input_squared_when_seen': sum(values) / width / count if count else None,
                        'sensitivity': 'NOT_MEASURED',
                        'coverage': 'UNOBSERVED' if count == 0 else 'OBSERVED'})
    return {'tensor': name, 'layer': int(expert.group(1)) if expert else None,
            'expert_tensor': bool(expert), 'expert_count': expected,
            'covered_experts': len(positive), 'zero_experts': zero,
            'positive_median_count': median, 'minimum_positive_count': min(positive) if positive else None,
            'maximum_count': max(counts), 'experts': experts,
            'coverage_fraction': len(positive) / expected,
            'statistic_interpretation': 'activation samples, not causal logit sensitivity'}


def extract(imatrix, bf16, baseline, provenance_path, output, verify_model_hashes=False):
    """Memory-map model headers and read only small imatrix numeric arrays."""
    import numpy as np
    from gguf import GGUFReader
    provenance = load_json(provenance_path)
    model = validate_source(provenance)
    expected = SOURCES[model]
    imatrix_sha = sha256_file(imatrix)
    if imatrix_sha != provenance['local_imatrix']['sha256']:
        raise ValueError('imatrix hash differs from recorded provenance')
    if expected.get('imatrix_sha256') and imatrix_sha != expected['imatrix_sha256']:
        raise ValueError('imatrix is not the pinned seed artifact')
    for file, entry in ((bf16, provenance['cpu_generated_same_source_reference']),
                        (baseline, provenance['local_candidate'])):
        if Path(file).stat().st_size != entry['bytes']:
            raise ValueError('model artifact size changed')
        if verify_model_hashes and sha256_file(file) != entry['sha256']:
            raise ValueError('model artifact SHA mismatch')
    r = GGUFReader(str(bf16), mode='r')
    q = GGUFReader(str(baseline), mode='r')
    im = GGUFReader(str(imatrix), mode='r')
    if r.fields['general.architecture'].contents() != 'lfm2moe':
        raise ValueError('wrong model architecture')
    if q.fields['general.architecture'].contents() != 'lfm2moe':
        raise ValueError('wrong quantized architecture')
    qnames = {t.name: t for t in q.tensors}
    if set(qnames) != {t.name for t in r.tensors}:
        raise ValueError('reference/baseline tensor inventory mismatch')
    stats = {t.name: t for t in im.tensors}
    inventory, missing, covered = [], [], []
    for t in r.tensors:
        qt = qnames[t.name]
        shape = [int(x) for x in t.shape]
        if shape != [int(x) for x in qt.shape]:
            raise ValueError('reference/baseline tensor shape mismatch')
        row = {'name': t.name, 'shape': shape, 'elements': int(t.n_elements),
               'bf16_type': t.tensor_type.name, 'baseline_type': qt.tensor_type.name,
               'bf16_payload_bytes': int(t.n_bytes), 'baseline_payload_bytes': int(qt.n_bytes)}
        ckey, skey = t.name + '.counts', t.name + '.in_sum2'
        if (ckey in stats) != (skey in stats):
            raise ValueError('unpaired imatrix counts and squared activations')
        if ckey in stats:
            c = np.asarray(stats[ckey].data).reshape(-1).astype('float64').tolist()
            s = np.asarray(stats[skey].data).reshape(-1).astype('float64').tolist()
            covered.append(coverage_entry(t.name, c, s, shape))
        elif EXPERT.fullmatch(t.name):
            missing.append(t.name)
        inventory.append(row)
    extra = sorted({name.removesuffix('.counts') for name in stats if name.endswith('.counts')}
                   - {t.name for t in r.tensors})
    if extra:
        raise ValueError('imatrix refers to tensors absent from exact Base')
    result = {'schema': SCHEMA + '.inventory', 'created_utc': datetime.now(timezone.utc).isoformat(),
              'source_model': model, 'source_revision': provenance['source_revision'],
              'source_safetensors_sha256': provenance.get('source_safetensors_sha256'),
              'bf16_sha256': provenance['cpu_generated_same_source_reference']['sha256'],
              'baseline_sha256': provenance['local_candidate']['sha256'],
              'imatrix_sha256': imatrix_sha, 'provenance_sha256': sha256_file(provenance_path),
              'models_rehashed_this_run': verify_model_hashes,
              'tensor_inventory': inventory, 'coverage': covered, 'missing_expert_imatrix': missing,
              'imatrix_metadata': {k: im.fields[k].contents() for k in im.fields if k.startswith('imatrix.')},
              'input_paths': {'bf16': str(bf16), 'baseline': str(baseline), 'imatrix': str(imatrix)},
              'gpu_used': False, 'model_inference': False, 'evidence': 'HOST / UNCLEAN',
              'limits': ['External calibration corpus role unknown; no clean evaluation claim.',
                         'Tensor counts are not causal sensitivity.',
                         'A 3D expert tensor has one GGUF dtype; individual expert overrides unsupported.',
                         'VRAM and throughput are NOT measured by this inventory.']}
    write_new(output, result)
    return result


def validate_inventory(inv):
    model = inv.get('source_model')
    if model not in SOURCES or inv.get('source_revision') != SOURCES[model]['revision']:
        raise ValueError('unrecognized exact-Base inventory')
    if inv.get('bf16_sha256') != SOURCES[model]['bf16_sha256']:
        raise ValueError('wrong Base reference artifact')
    names = [t['name'] for t in inv['tensor_inventory']]
    if len(set(names)) != len(names):
        raise ValueError('duplicate tensor name')
    for t in inv['tensor_inventory']:
        if tensor_bytes(t['shape'], t['baseline_type']) != t['baseline_payload_bytes']:
            raise ValueError('baseline tensor bytes inconsistent with dtype and shape')
    return {t['name']: t for t in inv['tensor_inventory']}


RUN_MATCH_FIELDS = ('source_model', 'source_revision', 'source_safetensors_sha256',
                    'reference_model_sha256', 'tokenizer_sha256', 'projection_sha256',
                    'quality_panel_sha256', 'throughput_inputs_sha256',
                    'backend_fingerprint_sha256', 'precision_domain', 'temperature',
                    'topk', 'attempted_positions', 'common_valid_positions_sha256',
                    'load_time_included', 'warmup_excluded')


def compare_runs(records):
    """Compare actual admitted runs, never impute missing performance metrics."""
    if len(records) < 2:
        raise ValueError('need matched reference/control plus candidate run')
    first = records[0]
    if any(k not in first for k in RUN_MATCH_FIELDS):
        raise ValueError('run contract incomplete')
    model = first['source_model']
    if model not in SOURCES or first['source_revision'] != SOURCES[model]['revision']:
        raise ValueError('run not pinned Base')
    if first['reference_model_sha256'] != SOURCES[model]['bf16_sha256']:
        raise ValueError('run reference is not same Base BF16')
    if first['precision_domain'] not in ('native_teacher_full_distribution', 'projected_student_distribution'):
        raise ValueError('unknown KL distribution; native and projected KL cannot be mixed')
    table = []
    for r in records:
        if r.get('is_bf16_reference'):
            if r.get('model_sha256') != SOURCES[model]['bf16_sha256']:
                raise ValueError('invalid BF16 reference exemption')
        elif (r.get('artifact_origin') != 'published_professional_release'
              or not r.get('publisher_repo')
              or not re.fullmatch(r'[0-9a-f]{40}', r.get('publisher_revision', ''))
              or not SHA_RE.fullmatch(r.get('publisher_provenance_receipt_sha256', ''))):
            raise ValueError('custom or unverified quant is not eligible: professional published artifact required')
        if r.get('evidence') != 'MEASURED_HOST_GPU' or r.get('admission_status') != 'admitted':
            raise ValueError('unexecuted or unadmitted run')
        if not SHA_RE.fullmatch(r.get('admission_receipt_sha256', '')) or not r.get('lease_id'):
            raise ValueError('missing admission receipt/lease')
        for k in RUN_MATCH_FIELDS:
            if r.get(k) != first[k]:
                raise ValueError('unmatched run condition: ' + k)
        seconds = float(r['forward_projection_write_seconds'])
        attempted, valid, common = (int(r[k]) for k in ('attempted_positions', 'valid_positions', 'common_valid_positions'))
        if not math.isfinite(seconds) or seconds <= 0 or not 0 < common <= valid <= attempted:
            raise ValueError('invalid measured throughput numerator/denominator')
        if not r.get('outputs_fully_flushed'):
            raise ValueError('partial output cannot establish throughput')
        memory = int(r['peak_vram_bytes'])
        if memory <= 0 or r.get('peak_vram_measurement') not in ('allocator_highwater', 'sampled_peak'):
            raise ValueError('missing actual memory measurement')
        kl = float(r['mean_kl_nats'])
        if not math.isfinite(kl) or kl < 0:
            raise ValueError('invalid measured KL')
        table.append({'arm': r['arm'], 'model_sha256': r['model_sha256'],
                      'mean_kl_nats': kl, 'valid_positions_per_sec': valid / seconds,
                      'common_valid_positions_per_sec': common / seconds,
                      'valid_fraction': valid / attempted, 'peak_vram_bytes': memory,
                      'peak_vram_measurement': r['peak_vram_measurement'],
                      'eos_delta': r.get('eos_delta'), 'tail_mass_delta': r.get('tail_mass_delta'),
                      'matched_student_quality': r.get('matched_student_quality')})
    if len({r['common_valid_positions'] for r in records}) != 1:
        raise ValueError('common-valid count mismatch')
    for item in table:
        item['dominated_on_measured_metrics'] = any(
            other is not item and other['mean_kl_nats'] <= item['mean_kl_nats']
            and other['common_valid_positions_per_sec'] >= item['common_valid_positions_per_sec']
            and other['peak_vram_bytes'] <= item['peak_vram_bytes']
            and (other['mean_kl_nats'] < item['mean_kl_nats']
                 or other['common_valid_positions_per_sec'] > item['common_valid_positions_per_sec']
                 or other['peak_vram_bytes'] < item['peak_vram_bytes']) for other in table)
    return {'schema': SCHEMA + '.comparison', 'matched_conditions': {k: first[k] for k in RUN_MATCH_FIELDS},
            'arms': table, 'automatic_promotion': False,
            'limits': ['Point-estimate Pareto screen, not an uncertainty-qualified winner.',
                       'Teacher KL is a screening surrogate; final decision needs paired student learning.',
                       'Common-valid numerator prevents faster-looking results from dropping harder targets.']}



def published_catalog(provenance, inventory):
    """Describe and evaluate a PUBLISHED checkpoint, without weight synthesis.

    Publication/provenance are necessary, not a certificate of quant quality.
    Only an explicitly verified professional release is eligible for selection.
    This inventory candidate still needs numerical/performance qualification.
    """
    model = validate_source(provenance)
    tensors = validate_inventory(inventory)
    if inventory['source_model'] != model:
        raise ValueError('different teacher inventory')
    local = provenance['local_candidate']
    if inventory['baseline_sha256'] != local['sha256']:
        raise ValueError('published artifact/inventory mismatch')
    repo, rev = provenance.get('upstream_candidate_repo'), provenance.get('upstream_repo_revision')
    if not repo or '/' not in repo or not re.fullmatch(r'[0-9a-f]{40}', rev or ''):
        raise ValueError('publisher and immutable release revision required')
    issues = []
    for row in inventory['coverage']:
        if row.get('expert_tensor') and row['zero_experts']:
            issues.append({'tensor': row['tensor'], 'unobserved_experts': row['zero_experts'],
                           'interpretation': 'UNKNOWN_SENSITIVITY_NOT_LOW_IMPORTANCE'})
    return {'schema': SCHEMA + '.published_selection',
            'owner_policy': 'PROFESSIONAL_PUBLISHED_EXACT_BASE_ONLY',
            'source_model': model, 'source_revision': provenance['source_revision'],
            'candidate': {'publisher_repo': repo, 'publisher_revision': rev,
                'artifact_sha256': local['sha256'], 'artifact_bytes': local['bytes'],
                'qualification': 'PUBLISHED_EXACT_BASE_CANDIDATE_NUMERICAL_QUALITY_UNMEASURED',
                'calibration_limitations': issues,
                'tensor_dtype_histogram': {dtype: sum(t['baseline_type'] == dtype for t in tensors.values())
                    for dtype in sorted({t['baseline_type'] for t in tensors.values()})}},
            'coverage_summary': {'expert_tensors': sum(c['expert_tensor'] for c in inventory['coverage']),
                'expert_tensor_slots': sum(c['expert_count'] for c in inventory['coverage'] if c['expert_tensor']),
                'unobserved_tensor_slots': sum(len(c['zero_experts']) for c in inventory['coverage'] if c['expert_tensor']),
                'missing_expert_stat_tensors': inventory['missing_expert_imatrix']},
            'reference': {'precision': 'BF16', 'sha256': inventory['bf16_sha256']},
            'unavailable_in_verified_inventory': ['published 8B Base Q5', 'published 8B Base Q6'],
            'comparison': {'native_KL': None, 'projected_KL': None, 'valid_positions_per_sec': None,
                           'peak_vram_bytes': None, 'matched_student_quality': None},
            'custom_quantization_allowed': False, 'weight_rewriting_allowed': False,
            'mixed_precision_policy': 'Audit publisher-provided tensor layouts only; do not change assignments.',
            'next_steps': ['Find professionally produced published exact-Base variants; pin provenance and bytes.',
                          'Score matching inputs and numerical backend, under fresh GPU admission.',
                          'Use fixed BF16 routes for expert-conditioned association, not causal per-expert claims.',
                          'Compare common-valid soft targets/sec and measured memory, then matched student quality.'],
            'gpu_execution_performed': False}


def select_published(provenance_path, inventory_path, output):
    result = published_catalog(load_json(provenance_path), load_json(inventory_path))
    result['provenance_sha256'] = sha256_file(provenance_path)
    result['inventory_sha256'] = sha256_file(inventory_path)
    write_new(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    x = modes.add_parser('extract')
    for key in ('imatrix', 'bf16', 'baseline', 'provenance', 'out'):
        x.add_argument('--' + key, type=Path, required=True)
    x.add_argument('--verify-model-hashes', action='store_true')
    s = modes.add_parser('select-published')
    for key in ('inventory', 'provenance', 'out'):
        s.add_argument('--' + key, type=Path, required=True)
    c = modes.add_parser('compare-runs')
    c.add_argument('--records', type=Path, required=True)
    c.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.mode == 'extract':
        result = extract(args.imatrix, args.bf16, args.baseline, args.provenance,
                         args.out, args.verify_model_hashes)
        result = {'tensor_count': len(result['tensor_inventory']), 'gpu_used': False}
    elif args.mode == 'select-published':
        result = select_published(args.provenance, args.inventory, args.out)
    else:
        result = compare_runs(load_json(args.records))
        write_new(args.out, result)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
