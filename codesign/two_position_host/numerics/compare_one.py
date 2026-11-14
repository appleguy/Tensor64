#!/usr/bin/env python3
"""One fixed-prompt checkpoint-QAT vs host-C raw-logit measurement, CPU only.

This is teacher-forced at the final prompt position; it does not compare T75
selection or free-running trajectories. Output directory must be new/private.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import time
import types

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
scripts = types.ModuleType("scripts")
scripts.__path__ = [str(ROOT / "scripts")]
sys.modules["scripts"] = scripts
import numpy as np
import torch
from experiments.g2b_sft_design import export_checkpoint_intermediate as exp
from scripts.g3_cpu_equivalence import compile_oracle, run_oracle, verify_checkpoint_export_binding
from scripts.g3_trained_assets import oracle_inputs

CK = '8f5d318a8d4f15c988b92ba89d4fc67ed5a8cf1da8575f0f2179b80db4217408'
EX = '60c43f558e530c8225d40c7c767794c90e1a2039f37625c2afcf2aa77fe918fb'
ARCH = 'e86cfa9358593cb396837787cc88db2fc4add7fef69b553c808e1efa7c953e92'
PROMPT = '80dd5182131c7be3b12a9f89b1ce5d5209e6c1fc0ab203c5c91409810b5094fe'

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'architecture', 'export', 'build', 'out'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--threads', type=int, default=4, choices=range(1, 9))
    a = p.parse_args()
    for name in ("checkpoint", "architecture", "export", "build"):
        setattr(a, name, getattr(a, name).resolve(strict=True))
    private = Path('/Volumes/NVM/Tensor64-Private').resolve()
    if not a.out.is_absolute() or not a.out.parent.resolve().is_relative_to(private):
        raise ValueError('output parent must resolve inside private root')
    a.out.mkdir(mode=0o700, exist_ok=False)
    start = time.monotonic()
    verify_checkpoint_export_binding(a.checkpoint, a.export, a.build, a.architecture, CK, EX)
    if exp.sha(a.architecture) != ARCH: raise ValueError('architecture pin')
    manifest = json.loads((a.export / 'manifest.json').read_text())
    prompt_path = a.build / 'oracle/prompts.bin'
    if exp.sha(prompt_path) != PROMPT: raise ValueError('prompt pin')
    raw = prompt_path.read_bytes()
    if len(raw) != 276 or raw[:8] != b'T64PRM01' or struct.unpack('>III', raw[8:20]) != (1,1,128):
        raise ValueError('prompt format')
    ids = list(struct.unpack('>128H', raw[20:]))
    if any(t >= 16384 for t in ids): raise ValueError('token out of range')
    bank = a.export / 'sol11_bank.bin'
    for name, path in [('sol11_bank.bin', bank), ('g3_rows.bin', a.build/'build/obj/fsroot/g3_rows.bin'),
                       ('g3_router.bin', a.build/'build/obj/fsroot/g3_router.bin'),
                       ('engram_kv_fused.bin', a.build/'engram_kv_fused.bin'),
                       ('engram_norms.bin', a.build/'engram_norms.bin'),
                       ('z3_head.bin', a.build/'build/obj/z3_head_host.bin')]:
        if exp.sha(path) != manifest['files'][name]['sha256']: raise ValueError('asset mismatch: '+name)
    geometry = json.loads((a.build/'manifest.json').read_text())
    reconstructed = oracle_inputs(a.export, geometry['moe_shared'], geometry['moe_expert'], a.build/'source_prompts.json')
    for key, path in [('x5_full', a.build/'oracle/weights_full.bin'), ('moe_experts', a.build/'oracle/moe_experts.bin')]:
        if hashlib.sha256(reconstructed[key]).hexdigest() != exp.sha(path): raise ValueError('asset mismatch: '+key)
    del reconstructed
    print('asset binding verified', flush=True)
    exe = compile_oracle(a.build, a.out)
    runtime = run_oracle(exe, a.build, bank, ids, a.out)[-1].copy()
    print('host C complete', flush=True)
    torch.set_num_threads(a.threads)
    model = exp.read_checkpoint(a.checkpoint, CK, json.loads(a.architecture.read_text()))
    model.s2_no_sync = True
    with torch.inference_mode():
        logits, _ = model(torch.tensor([ids], dtype=torch.long))
        trainer = logits[0, -1].float().numpy().copy()
    if not np.isfinite(runtime).all() or not np.isfinite(trainer).all(): raise ValueError('nonfinite')
    np.save(a.out/'runtime_logits.npy', runtime)
    np.save(a.out/'trainer_qat_logits.npy', trainer)
    diff = np.abs(runtime.astype(np.float64)-trainer.astype(np.float64))
    top = np.argsort(trainer)[-2:][::-1]
    result = {'schema':'b-wza2-one-position-v1', 'comparison':'checkpoint INT4 QAT q15 vs host C raw logits, teacher forced',
              'prompt_sha256': PROMPT, 'prompt_tokens':len(ids), 'position':127, 'input_token':ids[-1],
              'checkpoint_sha256':CK, 'export_manifest_sha256':EX, 'architecture_sha256':ARCH,
              'build_manifest_sha256':exp.sha(a.build/'manifest.json'), 'bank_sha256':exp.sha(bank),
              'max_abs':float(diff.max()), 'mean_abs':float(diff.mean()),
              'trainer_argmax':int(top[0]), 'runtime_argmax':int(runtime.argmax()),
              'trainer_top1_top2_margin':float(trainer[top[0]]-trainer[top[1]]),
              'python':sys.version, 'numpy':np.__version__, 'torch':torch.__version__, 'threads':a.threads,
              'script_sha256':exp.sha(Path(__file__)), 'reference_script_sha256':exp.sha(ROOT/'scripts/g3_cpu_equivalence.py'),
              'elapsed_seconds':time.monotonic()-start,
              'limits':'raw logits only; no T75 selection or free-running equivalence'}
    (a.out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result), flush=True)

if __name__ == '__main__': main()
