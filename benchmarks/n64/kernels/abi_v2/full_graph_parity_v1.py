#!/usr/bin/env python3
"""SCO-591: bind the CE checkpoint to ABI-v2 serialization diagnostics.

This runs the training PyTorch graph twice: QAT/FP32 scales versus weights
decoded from ABI-v2 Q15 tiles and FP16 Engram rows. It is NOT an integer
packed graph or an RSP oracle. Acceptance is therefore always unverified,
even if these diagnostic thresholds pass. No checkpoint values enter Git.

Run from the repository root with the CPU training venv::

    python -m benchmarks.n64.kernels.abi_v2.full_graph_parity_v1 \
        --output /Volumes/NVM/Tensor64-Private/sco340/parity_v1/run-v1

The default measures 20 public prompts plus two synthetic inputs. Optional
--decode-tokens 64 compares free-running HOST streams; it cannot establish
packed/RSP agreement. Exit 2 means acceptance unverified, 1 means an error,
and --self-test exits 0 on success. Each output directory is a new receipt.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import types
import unittest

ROOT = Path(__file__).resolve().parents[4]
PRIVATE = Path('/Volumes/NVM/Tensor64-Private/sco340/parity_v1')
CHECKPOINT = PRIVATE.parent / 'ce-final-0fffd9c7.pt'
CHECKPOINT_SHA = '0fffd9c7f16ea7e369e140fd2a2ff0478c467dc55e3883c752bb3d08d8608983'
TOKENIZER = Path('/Volumes/NVM/Tensor64-Private/working/training_panel/lightning16k_ce_globalmass_v1_final/tokenizer.json')
TOKENIZER_SHA = 'b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98'
ARCH = ROOT / 'experiments/teacher_transfer_v1/lightning16k_moe_engram_rank128_arch_draft_v1.json'
ARCH_SHA = 'e86cfa9358593cb396837787cc88db2fc4add7fef69b553c808e1efa7c953e92'
EPSILON = 0.01
LIMIT = 0.0102
PROMPTS = (
    'What is the capital of France?', 'Why is the sky blue?',
    'How many legs does a spider have?', 'Who wrote Romeo and Juliet?',
    'What do plants need to grow?', 'What is water made of?',
    'Which planet is closest to the sun?', 'Why do we sleep?',
    'What is two plus three?', 'Name the four seasons.',
    'Explain how rain forms.', 'What does a thermometer measure?',
    'Why do birds have feathers?', 'How do you make a cup of tea?',
    'What is the opposite of hot?', 'Name three common fruits.',
    'What does the heart do?', 'Why should we wash our hands?',
    'What is a triangle?', 'Write one sentence about the ocean.',
)
RESIDUALS = (
    'UNCLEAN: 178 legacy train hits and four validation hits remain unmapped.',
    '11 documents / 15 exact pairs and 287 documents / 419 containment-plus-answer pairs remain review candidates.',
    'Pretraining-window MinHash, semantic/source-family and SFT all-turn overlap remain untested.',
    'Final confirmation and lockbox membership remain unresolved; no lockbox is accessed.',
    'No clean-data claim.',
)


def sha(path):
    """Small source inputs only; checkpoint hashing uses the hardware zhash CLI."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checkpoint_hash(path):
    result = subprocess.run(['zhash', str(path)], capture_output=True, text=True, check=True)
    fields = result.stdout.strip().split(None, 1)
    if (len(fields) != 2 or len(fields[0]) != 64
            or any(c not in '0123456789abcdef' for c in fields[0])
            or fields[1] != str(path)):
        raise ValueError('unexpected zhash response')
    return fields[0]


def save(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def dependency_hashes():
    paths = set((ROOT / 'experiments/t64_quality').glob('*.py'))
    paths.update(Path(__file__).parent.glob('*.py'))
    for package in ('experiments', 'benchmarks', 'benchmarks/n64', 'benchmarks/n64/kernels'):
        init = ROOT / package / '__init__.py'
        if init.exists():
            paths.add(init)
    paths.update(ROOT / 'benchmarks/n64/kernels' / name for name in
                 ('student_v1_graph.py', 'student_v1_math.py', 'student_v1_manifest.py'))
    paths.add(ARCH)
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}


def check_sources(before, loaded):
    """Guard every locally imported source, including late imports, from run start."""
    checked = {}
    for module in loaded:
        file = getattr(module, '__file__', None)
        if file is None:
            continue
        # PyTorch registers virtual operator namespaces with relative pseudo
        # filenames such as _ops.py. They are not repository source modules.
        if not Path(file).is_absolute():
            continue
        p = Path(file).resolve()
        if not p.is_relative_to(ROOT) or p.suffix != '.py':
            continue
        key = str(p.relative_to(ROOT))
        if key not in before or sha(p) != before[key]:
            raise RuntimeError(f'locally imported source changed or was not pinned: {key}')
        checked[key] = before[key]
    for key in (str(ARCH.relative_to(ROOT)), str(Path(__file__).relative_to(ROOT))):
        if sha(ROOT / key) != before[key]:
            raise RuntimeError(f'input changed during execution: {key}')
        checked[key] = before[key]
    return checked


def make_model(hyb, state, cfg, torch):
    # Avoid initializing two 3.7 GB models. All saved tensors are CPU, mapped
    # read-only by convention; parameter replacement never writes into them.
    with torch.device('meta'):
        model = hyb.T64CSHybrid(hyb.T64CSConfig(**cfg))
    model.load_state_dict(state, strict=True, assign=True)
    model.rope = hyb.RotaryEmbedding(cfg['head_dim'], cfg['max_seq_len'], cfg['rope_base'])
    model.engram._device_stats = torch.zeros_like(model.engram._device_stats, device='cpu')
    if any(t.device.type != 'cpu' for t in (*model.parameters(), *model.buffers())):
        raise ValueError('unmaterialized or non-CPU model state')
    model.eval()
    model.collect_stats = False
    model.moe_telemetry_log_only = True
    model.s2_no_sync = True
    model.engram.collect_stats = False
    return model


def export_weights(source, target, exporter, torch, np):
    """Decode real serialized bytes; bound table scratch to 32768 rows."""
    rows = []
    for name, param in source.named_parameters():
        if name.startswith('engram.tables.'):
            arr = param.detach().numpy()
            decoded = np.empty(arr.shape, np.float32)
            digest = hashlib.sha256()
            count = 0
            for start in range(0, arr.shape[0], 32768):
                part = arr[start:start + 32768]
                blob = exporter.pack_rows_int4_fp16(part)
                raw = np.frombuffer(blob, np.uint8).reshape(-1, 34)
                if np.any(np.any(part != 0, axis=1) & np.all(raw[:, :32] == 0x88, axis=1)):
                    raise ValueError(f'nonzero Engram row erased in {name}')
                decoded[start:start + len(part)] = exporter.unpack_rows_int4_fp16(blob, len(part))
                digest.update(blob)
                count += len(blob)
            value = torch.from_numpy(decoded)
            packed = {'format': 'int4-fp16-row', 'bytes': count, 'sha256': digest.hexdigest()}
        else:
            proxy = types.SimpleNamespace(cfg=source.cfg, named_parameters=lambda: [(name, param)])
            blobs = []
            original = exporter.pack_tiles

            def capture(*args, **kwargs):
                blob = original(*args, **kwargs)
                blobs.append({'format': 'int4-q15-tile', 'bytes': len(blob),
                              'sha256': hashlib.sha256(blob).hexdigest()})
                return blob

            exporter.pack_tiles = capture
            try:
                values = exporter.dequant_model_weights(proxy, 4, scale_format='q15')
            finally:
                exporter.pack_tiles = original
            if name not in values:
                continue
            value = values[name]
            if len(blobs) != 1:
                raise ValueError(f'missing serialized weight evidence: {name}')
            packed = blobs[0]
        owner, leaf = name.rsplit('.', 1) if '.' in name else ('', name)
        setattr(target.get_submodule(owner), leaf, torch.nn.Parameter(value, requires_grad=False))
        rows.append({'name': name, 'shape': list(param.shape), 'packed': packed})
        print('exported', name, flush=True)
    return rows


class Routes:
    """Trace actual dynamic routes; replay IDs AND gates only for the fixed control."""
    def __init__(self, model, torch, reference=None):
        self.model, self.torch, self.reference = model, torch, reference
        self.rows = []

    @contextlib.contextmanager
    def install(self):
        model, torch = self.model, self.torch
        original = model._route

        def route(router, h, collect_stats=True):
            out = original(router, h, collect_stats=collect_stats)
            lg = torch.nn.functional.linear(h.float(), model.routers[router].weight.float())
            top = lg.topk(2, -1).values
            row = {'router': router, 'ids': out[0].clone(), 'weights': out[1].clone(),
                   'margin': (top[:, 0] - top[:, 1]).clone()}
            if self.reference is not None:
                i = len(self.rows)
                if i >= len(self.reference):
                    raise ValueError('too many router calls during fixed replay')
                ref = self.reference[i]
                if ref['router'] != router or ref['ids'].shape != out[0].shape:
                    raise ValueError('fixed replay identity/shape mismatch')
                out = (ref['ids'].clone(), ref['weights'].clone(), *out[2:])
            self.rows.append(row)
            return out

        model._route = route
        try:
            yield self
        finally:
            model._route = original
        if self.reference is not None and len(self.rows) != len(self.reference):
            raise ValueError('too few router calls during fixed replay')

    def run(self, ids):
        with self.install():
            logits = self.model(self.torch.tensor([ids], dtype=self.torch.long, device='cpu'))[0]
        if not bool(self.torch.isfinite(logits).all()):
            raise ValueError('nonfinite logits')
        return logits


def difference(ref, got, torch):
    if ref.shape != got.shape or ref.numel() == 0:
        raise ValueError('invalid logit comparison shape')
    delta = (ref - got).abs()
    return {'max_abs': float(delta.max()), 'mean_abs': float(delta.mean()),
            'elements': ref.numel(), 'argmax_changed': int((ref.argmax(-1) != got.argmax(-1)).sum())}


def disposition(fixed, margins, prompts, tokens):
    return {
        'accepted': False,
        'status': 'unverified_missing_independent_graphs',
        'diagnostics': {'fixed_route_threshold_pass': fixed <= LIMIT,
                        'dynamic_flip_margin_pass': margins,
                        'greedy_host_prompts': prompts, 'greedy_host_tokens_per_prompt': tokens},
        'gates': {'fixed_route_packed_graph': None, 'dynamic_packed_graph': None,
                  'greedy_packed_vs_rsp_20x64': None},
        'missing': ['Complete checkpoint-bound packed integer graph.',
                    'Independent complete RSP arithmetic oracle for the same graph.'],
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path)
    ap.add_argument('--decode-tokens', type=int, default=0, choices=(0, 64))
    ap.add_argument('--threads', type=int, default=2, choices=range(1, 9))
    ap.add_argument('--self-test', action='store_true')
    args = ap.parse_args(argv)
    if args.self_test:
        return 0 if unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(ContractTests)).wasSuccessful() else 1
    if args.output is None or not args.output.resolve().is_relative_to(PRIVATE.resolve()):
        ap.error('--output must be a new directory below the private parity_v1 root')
    start = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    receipt = {'schema': 'sco591-host-serialization-v1', 'label': 'HOST CPU / UNCLEAN',
               'accepted': False, 'residuals': RESIDUALS, 'device': 'cpu',
               'graph_independence': False, 'rsp_oracle_available': False,
               'reference': 'source PyTorch QAT, original FP32 scales/float activations',
               'candidate': 'same PyTorch graph, ABI-v2 decoded Q15/FP16 weights/float activations',
               'epsilon': EPSILON, 'fixed_threshold': LIMIT}
    try:
        before = dependency_hashes()
        if checkpoint_hash(CHECKPOINT) != CHECKPOINT_SHA:
            raise ValueError('checkpoint SHA mismatch')
        if sha(TOKENIZER) != TOKENIZER_SHA or sha(ARCH) != ARCH_SHA:
            raise ValueError('tokenizer/architecture SHA mismatch')
        cpstat = CHECKPOINT.stat()
        receipt.update(checkpoint_sha256=CHECKPOINT_SHA, checkpoint_bytes=cpstat.st_size,
                       tokenizer_sha256=TOKENIZER_SHA, architecture_sha256=ARCH_SHA)
        print('checkpoint SHA verified', flush=True)
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '0'
        import numpy as np
        import torch
        from tokenizers import Tokenizer
        from experiments.t64_quality import t64cs_hybrid as hyb
        from benchmarks.n64.kernels.abi_v2 import export_tile_bits_v2 as exporter
        from benchmarks.n64.kernels.abi_v2.router_v2 import route_top1
        from benchmarks.n64.kernels.abi_v2.route_audit_v2 import compare_routes
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)
        torch.set_grad_enabled(False)
        receipt.update(torch=torch.__version__, numpy=np.__version__, python=sys.version,
                       platform=platform.platform(), threads=torch.get_num_threads())
        cfg = json.loads(ARCH.read_text())
        ck = torch.load(CHECKPOINT, map_location='cpu', weights_only=True, mmap=True)
        if ck['arch_config'] != cfg or cfg['vocab_size'] != 16384 or not ck['qat_enabled']:
            raise ValueError('unexpected checkpoint architecture/QAT state')
        receipt['checkpoint_metadata'] = {k: ck[k] for k in ('step', 'tokens_seen', 'qat_enabled')}
        ref = make_model(hyb, ck['model_state_dict'], cfg, torch)
        candidate = make_model(hyb, ck['model_state_dict'], cfg, torch)
        ref.enable_qat(True)
        candidate.enable_qat(False)
        for m in (ref, candidate):
            m._route = types.MethodType(route_top1, m)
        receipt['weights'] = export_weights(ref, candidate, exporter, torch, np)
        receipt['sources'] = check_sources(before, list(sys.modules.values()))
        save(args.output / 'export.json', receipt)
        tok = Tokenizer.from_file(str(TOKENIZER))
        fixtures = [{'name': f'public_{i:02}', 'ids': tok.encode('User: ' + p + '\nAssistant:', add_special_tokens=False).ids}
                    for i, p in enumerate(PROMPTS)]
        fixtures.extend([{'name': 'synthetic_0', 'ids': [0]},
                         {'name': 'synthetic_1', 'ids': [0, 1, 16383, 0, 1, 42, 16383, 0]}])
        if any(not f['ids'] or len(f['ids']) + args.decode_tokens > cfg['max_seq_len'] for f in fixtures):
            raise ValueError('empty prompt or context overflow')
        save(args.output / 'fixtures.json', {'prompts': PROMPTS, 'fixtures': fixtures})
        results, greedy = [], []
        for f in fixtures:
            r, c = Routes(ref, torch), Routes(candidate, torch)
            rl, cl = r.run(f['ids']), c.run(f['ids'])
            fixed = Routes(candidate, torch, r.rows)
            fl = fixed.run(f['ids'])
            flips, margin_pass = compare_routes(r.rows, c.rows, EPSILON)
            results.append({'fixture': f['name'], 'fixed_routes_and_gates': difference(rl, fl, torch),
                            'dynamic': difference(rl, cl, torch), 'flips': flips,
                            'margin_pass': margin_pass, 'route_calls': len(r.rows),
                            'route_decisions': sum(row['ids'].numel() for row in r.rows)})
            print(f['name'], 'fixed_max', results[-1]['fixed_routes_and_gates']['max_abs'],
                  'flips', len(flips), flush=True)
            save(args.output / 'prefill.json', results)
        # No KV cache or optimized graph is substituted: each independent stream
        # recomputes its full prefix through the same source graph.
        for f in fixtures[:len(PROMPTS)] if args.decode_tokens else ():
            rseq, cseq = list(f['ids']), list(f['ids'])
            rtokens, ctokens = [], []
            for step in range(args.decode_tokens):
                rl = ref(torch.tensor([rseq], dtype=torch.long, device='cpu'))[0][0, -1]
                cl = candidate(torch.tensor([cseq], dtype=torch.long, device='cpu'))[0][0, -1]
                if not bool(torch.isfinite(rl).all() and torch.isfinite(cl).all()):
                    raise ValueError('nonfinite greedy logits')
                ri, ci = int(rl.argmax()), int(cl.argmax())
                rtokens.append(ri)
                ctokens.append(ci)
                rseq.append(ri)
                cseq.append(ci)
            greedy.append({'fixture': f['name'], 'reference_ids': rtokens, 'candidate_ids': ctokens,
                           'identical': rtokens == ctokens,
                           'first_divergence': next((i for i, (a, b) in enumerate(zip(rtokens, ctokens)) if a != b), None)})
            print(f['name'], 'greedy HOST identical', greedy[-1]['identical'], flush=True)
            save(args.output / 'greedy-host.json', greedy)
        fixed_max = max(r['fixed_routes_and_gates']['max_abs'] for r in results)
        receipt['prefill_summary'] = {'fixtures': len(results), 'public_prompts': len(PROMPTS),
            'fixed_route_max_abs': fixed_max, 'dynamic_max_abs': max(r['dynamic']['max_abs'] for r in results),
            'route_decisions': sum(r['route_decisions'] for r in results),
            'route_flips': sum(len(r['flips']) for r in results),
            'route_flip_margins': [x['reference_margin'] for r in results for x in r['flips']]}
        receipt['greedy_host_summary'] = {'prompts': len(greedy), 'tokens_per_prompt': args.decode_tokens,
                                        'identical_prompts': sum(g['identical'] for g in greedy),
                                        'packed_rsp_acceptance': False}
        receipt['acceptance'] = disposition(fixed_max, all(r['margin_pass'] for r in results), len(greedy), args.decode_tokens)
        receipt['sources'] = check_sources(before, list(sys.modules.values()))
        endstat = CHECKPOINT.stat()
        identity = lambda st: (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        if identity(endstat) != identity(cpstat) or checkpoint_hash(CHECKPOINT) != CHECKPOINT_SHA:
            raise ValueError('checkpoint changed during execution')
        if sha(TOKENIZER) != TOKENIZER_SHA:
            raise ValueError('tokenizer changed during execution')
        receipt['inputs_unchanged'] = True
        receipt['state'] = 'diagnostics_complete_acceptance_unverified'
        return 2
    except Exception as exc:
        receipt['state'] = 'error'
        receipt['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        receipt['wall_seconds'] = time.monotonic() - start
        save(args.output / 'receipt.json', receipt)
        print('receipt', str(args.output / 'receipt.json'), 'state', receipt.get('state'), flush=True)


class ContractTests(unittest.TestCase):
    def test_20_distinct_public_prompts(self):
        self.assertEqual(len(PROMPTS), 20)
        self.assertEqual(len(set(PROMPTS)), 20)

    def test_diagnostic_success_never_implies_acceptance(self):
        result = disposition(0.0, True, 20, 64)
        self.assertFalse(result['accepted'])
        self.assertTrue(all(value is None for value in result['gates'].values()))

    def test_numerical_failure_is_retained(self):
        result = disposition(LIMIT + 0.000001, False, 0, 0)
        self.assertFalse(result['diagnostics']['fixed_route_threshold_pass'])
        self.assertFalse(result['diagnostics']['dynamic_flip_margin_pass'])

    @staticmethod
    def route_fixture():
        import torch

        class Model:
            routers = [types.SimpleNamespace(weight=torch.tensor([[1.0], [0.0]]))]

            def _route(self, router, h, collect_stats=True):
                return (torch.zeros((len(h), 1), dtype=torch.long),
                        torch.full((len(h), 1), 0.5), None, None, None)

            def __call__(self, ids):
                idx, weights, *_ = self._route(0, ids.float().reshape(-1, 1))
                return ((idx.float() + weights).reshape(1, -1, 1), None)

        reference = [{'router': 0, 'ids': torch.ones((1, 1), dtype=torch.long),
                      'weights': torch.full((1, 1), 0.25)}]
        return Model(), torch, reference

    def test_fixed_control_replays_both_ids_and_gates(self):
        model, torch, reference = self.route_fixture()
        original = model._route
        self.assertEqual(float(Routes(model, torch).run([3]).item()), 0.5)
        self.assertEqual(float(Routes(model, torch, reference).run([3]).item()), 1.25)
        self.assertEqual(model._route, original)

    def test_replay_rejects_wrong_router_and_restores_method(self):
        model, torch, reference = self.route_fixture()
        original = model._route
        reference[0]['router'] = 1
        with self.assertRaisesRegex(ValueError, 'identity/shape'):
            Routes(model, torch, reference).run([3])
        self.assertEqual(model._route, original)

    def test_replay_rejects_missing_calls_and_restores_method(self):
        model, torch, reference = self.route_fixture()
        original = model._route
        with self.assertRaisesRegex(ValueError, 'too few'):
            Routes(model, torch, reference + reference).run([3])
        self.assertEqual(model._route, original)


if __name__ == '__main__':
    sys.exit(main())
