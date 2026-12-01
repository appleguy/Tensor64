#!/usr/bin/env python3
"""HOST/UNCLEAN graph-reuse experiment, not a packed or RSP oracle."""
import ctypes
import hashlib
import json
import pathlib
import struct
import subprocess
import types

import audit_ce_router_binding_v2 as base
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

HERE = pathlib.Path(__file__).resolve().parent
SOURCES = [HERE / n for n in ('router_input_bits_v2.c', 'router_q30_core_v2.c',
                               'router_gate_bits_v2.c', 'router_v2.py',
                               'audit_ce_router_binding_v2.py')]


def main():
    out = HERE / 'integer_router_checkpoint_retry_v2'
    out.mkdir(exist_ok=False)
    tracked = SOURCES + [pathlib.Path(__file__), HERE / 'input_binding_router_retry_v2.json']
    hashes = {str(p): base.sha_file(p) for p in tracked}
    manifest = base.check_inputs()
    lib = out / 'router.dylib'
    subprocess.run(['cc', '-std=c11', '-Wall', '-Wextra', '-Werror', '-O2',
                    '-shared', *map(str, SOURCES[:3]), '-o', str(lib)], check=True)
    fn = ctypes.CDLL(str(lib)).router_gate_bits
    fn.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                   ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_uint32)]
    fn.restype = ctypes.c_int

    def candidate(logits):
        shape = logits.shape
        flat = logits.detach().cpu().contiguous().view(-1, shape[-1])
        ids, gates = [], []
        for row in flat:
            bits = row.numpy().view('uint32')
            arr = (ctypes.c_uint32 * len(bits))(*map(int, bits))
            winner, gate = ctypes.c_size_t(), ctypes.c_uint32()
            if fn(arr, len(bits), ctypes.byref(winner), ctypes.byref(gate)):
                raise ValueError('candidate rejected logits')
            ids.append(winner.value)
            gates.append(struct.unpack('=f', struct.pack('=I', gate.value))[0])
        return (torch.tensor(ids, dtype=torch.long).reshape(*shape[:-1], 1),
                torch.tensor(gates, dtype=torch.float32).reshape(*shape[:-1], 1))

    def route(model, router, h, collect_stats=True):
        # Preserve stats and auxiliary losses, replacing only the selected route/gate.
        old = base.route_top1(model, router, h, collect_stats)
        if not model.cfg.moe_top1_raw_gate or model.cfg.moe_top1_st_gate:
            raise ValueError('experiment requires raw gate without straight-through scaling')
        idx, gate = candidate(F.linear(h.float(), model.routers[router].weight.float()))
        return idx, gate, *old[2:]

    cfg = json.loads((base.ROOT / 'experiments/teacher_transfer_v1/lightning16k_moe_engram_rank128_arch_draft_v1.json').read_text())
    ck = torch.load(base.CP, map_location='cpu', weights_only=True, mmap=True)
    if ck['arch_config'] != cfg:
        raise ValueError('architecture mismatch')
    model = base.ga.make_model(cfg)
    model.load_state_dict(ck['model_state_dict'], strict=True)
    del ck
    model.enable_qat(True)
    tok_path = next(x['path'] for x in manifest['inputs'] if x['path'].endswith('/tokenizer.json'))
    tok = Tokenizer.from_file(tok_path)
    fixtures = [{'name': f'public_{i}', 'ids': tok.encode('User: ' + p + '\nAssistant:', add_special_tokens=False).ids[:512]}
                for i, p in enumerate(base.ex.PROMPTS)]
    fixtures += [{'name': 'synthetic_0', 'ids': [0]}, {'name': 'synthetic_1', 'ids': [0, 1, 16383, 0, 1, 42, 16383, 0]}]
    rows = []
    for fixture in fixtures:
        model._route = types.MethodType(base.route_top1, model)
        ref = base.ga.Trace(model)
        ref_logits = ref.run(fixture['ids'])
        same_input_max = 0.0
        same_input_flips = 0
        for record in ref.routes:
            ids, weights = candidate(record['logits'])
            same_input_flips += int((ids != record['ids']).sum())
            same_input_max = max(same_input_max, float((weights - record['weights']).abs().max()))
        model._route = types.MethodType(route, model)
        trial = base.ga.Trace(model)
        trial_logits = trial.run(fixture['ids'])
        flips, margin_pass = base.compare_routes(ref.routes, trial.routes)
        rows.append({'fixture': fixture['name'], 'ids': fixture['ids'],
                     'same_input_gate_max_abs': same_input_max, 'same_input_flips': same_input_flips,
                     'dynamic': base.ga.summarize_logits(ref_logits, trial_logits),
                     'reference_calls': len(ref.routes), 'candidate_calls': len(trial.routes),
                     'route_total': sum(x['ids'].numel() for x in ref.routes),
                     'flips': flips, 'margin_pass': margin_pass})
        (out / 'partial.json').write_text(json.dumps(rows, indent=2, allow_nan=False) + '\n')
        print(fixture['name'], 'gate_max', same_input_max, 'logit_max', rows[-1]['dynamic']['max_abs'],
              'flips', len(flips), flush=True)
    base.check_inputs()
    if any(base.sha_file(p) != hashes[str(p)] for p in tracked):
        raise RuntimeError('source changed during experiment')
    result = {'label': 'HOST / UNCLEAN; graph reuse; not packed or RSP parity',
              'checkpoint_sha256': base.EXPECTED, 'source_sha256': hashes,
              'library_sha256': base.sha_file(lib), 'torch': torch.__version__,
              'epsilon': 0.01, 'fixtures': rows}
    (out / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print('COMPLETE', flush=True)


if __name__ == '__main__':
    main()
