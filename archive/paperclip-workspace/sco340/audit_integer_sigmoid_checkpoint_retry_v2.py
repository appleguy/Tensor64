#!/usr/bin/env python3
"""HOST/UNCLEAN checkpoint diagnostic; graph reuse, not packed/RSP parity."""
import ctypes
import json
import pathlib
import struct
import subprocess
import types

import audit_ce_router_binding_v2 as base
import torch
from tokenizers import Tokenizer

HERE = pathlib.Path(__file__).resolve().parent
SOURCES = [HERE / n for n in ('sigmoid_q30_v2.c', 'router_input_bits_v2.c',
                               'router_q30_core_v2.c')]


def install_sigmoid(model, fn, observations):
    """Patch only calls made inside Engram.forward; fail on changed call shape."""
    original_forward = model.engram.forward
    original_sigmoid = torch.sigmoid

    def forward(self, *args, **kwargs):
        calls = []

        def substitute(z):
            if z.device.type != 'cpu' or z.dtype != torch.float32 or z.shape[-1] != 1:
                raise ValueError('unexpected memory sigmoid input')
            values = []
            for value in z.detach().contiguous().view(-1):
                bits = struct.unpack('=I', struct.pack('=f', float(value)))[0]
                out = ctypes.c_uint32()
                if fn(bits, ctypes.byref(out)):
                    raise ValueError('candidate rejected memory sigmoid input')
                values.append(struct.unpack('=f', struct.pack('=I', out.value))[0])
            candidate = torch.tensor(values, dtype=torch.float32).reshape(z.shape)
            reference = original_sigmoid(z)
            calls.append(float((candidate - reference).abs().max()))
            return candidate

        torch.sigmoid = substitute
        try:
            result = original_forward(*args, **kwargs)
        finally:
            torch.sigmoid = original_sigmoid
        if len(calls) != 1:
            raise RuntimeError('expected exactly one memory sigmoid call')
        observations.extend(calls)
        return result

    model.engram.forward = types.MethodType(forward, model.engram)


def main():
    out = HERE / 'integer_sigmoid_checkpoint_retry_v2'
    out.mkdir(exist_ok=False)
    tracked = SOURCES + [pathlib.Path(__file__), HERE / 'audit_ce_router_binding_v2.py',
                         HERE / 'input_binding_router_retry_v2.json']
    hashes = {str(p): base.sha_file(p) for p in tracked}
    manifest = base.check_inputs()
    lib = out / 'sigmoid.dylib'
    subprocess.run(['cc', '-std=c11', '-Wall', '-Wextra', '-Werror', '-O2',
                    '-shared', *map(str, SOURCES), '-o', str(lib)], check=True)
    fn = ctypes.CDLL(str(lib)).sigmoid_q30_bits
    fn.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]
    fn.restype = ctypes.c_int
    cfg = json.loads((base.ROOT / 'experiments/teacher_transfer_v1/lightning16k_moe_engram_rank128_arch_draft_v1.json').read_text())
    ck = torch.load(base.CP, map_location='cpu', weights_only=True, mmap=True)
    if ck['arch_config'] != cfg:
        raise ValueError('architecture mismatch')
    model = base.ga.make_model(cfg)
    model.load_state_dict(ck['model_state_dict'], strict=True)
    del ck
    model.enable_qat(True)
    model._route = types.MethodType(base.route_top1, model)
    tok_path = next(x['path'] for x in manifest['inputs'] if x['path'].endswith('/tokenizer.json'))
    tok = Tokenizer.from_file(tok_path)
    fixtures = [{'name': f'public_{i}', 'ids': tok.encode('User: ' + p + '\nAssistant:', add_special_tokens=False).ids[:512]}
                for i, p in enumerate(base.ex.PROMPTS)]
    fixtures += [{'name': 'synthetic_0', 'ids': [0]}, {'name': 'synthetic_1', 'ids': [0, 1, 16383, 0, 1, 42, 16383, 0]}]
    rows = []
    original = model.engram.forward
    for fixture in fixtures:
        model.engram.forward = original
        ref = base.ga.Trace(model)
        ref_logits = ref.run(fixture['ids'])
        observed = []
        install_sigmoid(model, fn, observed)
        trial = base.ga.Trace(model)
        trial_logits = trial.run(fixture['ids'])
        if not observed:
            raise RuntimeError('memory gate was never exercised')
        flips, margin_pass = base.compare_routes(ref.routes, trial.routes)
        rows.append({'fixture': fixture['name'], 'ids': fixture['ids'],
                     'memory_calls': len(observed), 'same_input_gate_max_abs': max(observed),
                     'dynamic': base.ga.summarize_logits(ref_logits, trial_logits),
                     'reference_calls': len(ref.routes), 'candidate_calls': len(trial.routes),
                     'route_total': sum(x['ids'].numel() for x in ref.routes),
                     'flips': flips, 'margin_pass': margin_pass})
        (out / 'partial.json').write_text(json.dumps(rows, indent=2, allow_nan=False) + '\n')
        print(fixture['name'], rows[-1]['dynamic']['max_abs'], len(flips), flush=True)
    base.check_inputs()
    if any(base.sha_file(p) != hashes[str(p)] for p in tracked):
        raise RuntimeError('source changed during experiment')
    result = {'label': 'HOST / UNCLEAN; graph reuse; sigmoid only; not packed or RSP parity',
              'checkpoint_sha256': base.EXPECTED, 'source_sha256': hashes,
              'library_sha256': base.sha_file(lib), 'torch': torch.__version__,
              'epsilon': 0.01, 'fixtures': rows}
    (out / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print('COMPLETE', flush=True)


if __name__ == '__main__':
    main()
