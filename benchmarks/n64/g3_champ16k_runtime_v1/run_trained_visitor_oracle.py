#!/usr/bin/env python3
"""Host C oracle for the linked trained D640 8K ASCII visitor; no device access."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

from tokenizers import Tokenizer
from stage_visitor_tokenizer import stage

HERE = Path(__file__).resolve().parent
PROMPTS = (
    'What is 7 times 8?',
    'Name the capital of France.',
    'Write one sentence about why the sky looks blue.',
)
RETAINED_EXPECTED_SHA = '9b68cdddf442f21e696a7e703ab4a2b8904ee5c12e7d0a458a85ba52052f7bac'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open('rb') as fd:
        return hashlib.file_digest(fd, 'sha256').hexdigest()


def check(path, expected):
    if file_sha(path) != expected:
        raise ValueError(f'input SHA mismatch: {path.name}')
    return path


def replace(s, old, new):
    if s.count(old) != 1:
        raise ValueError(f'trained replay source drift: {old[:65]}')
    return s.replace(old, new)


def stage_host(s):
    s = replace(s, '#include "t75_sampler.c"\nstatic t64_t75 g3_t75;\n', '')
    s = replace(s, '#include "host_binding.h"', '#include "host_binding.h"\n#include "host_visitor_oracle.inc"')
    s = replace(s, 'if (argc != 6 + (X5V6_MOE_E != 0)) return 2;', 'if (argc != 9) return 2;')
    lo = s.index('    if (!weights || !prompts')
    hi = s.index('    if (fn != X5R_KV_BYTES', lo)
    s = s[:lo] + '''    if (!weights || !prompts || !fused || !norms || !sustained_bank || pn > 128) return 3;
    unsigned cap = (unsigned)strtoul(argv[8], NULL, 10);
    if (!cap || cap > 128) return 3;
''' + s[hi:]
    lo = s.index('    memcpy(sustained_ids, prompts + 20, 256);')
    hi = s.index('    fclose(sustained_bank);', lo)
    return s[:lo] + '    if (!oracle_run(&m, &be, prompts, pn, argv[7], cap)) return 14;\n' + s[hi:]


def verify_result(result, expected_ids, cap, eos, vocab):
    lines = result.stdout.decode('ascii').splitlines()
    if not lines or lines[0].split() != ['P', *map(str, expected_ids)]:
        raise ValueError('C cart/template IDs disagree with independent tokenizer/template')
    if len(lines) < 4 or (len(lines)-2) % 2:
        raise ValueError('missing C oracle records')
    count = (len(lines)-2)//2
    if len(result.stderr) != count*vocab*4:
        raise ValueError('Q6 capture length mismatch')
    history, seen, steps = expected_ids[:], set(expected_ids), []
    for i in range(count):
        label, pos, prior, crc = lines[1 + i*2].split()
        token_label, token = lines[2 + i*2].split()
        token = int(token)
        q = struct.unpack_from(f'={vocab}i', result.stderr, i*vocab*4)
        independent = max(range(vocab), key=lambda j: (q[j]*(130 if j not in seen else 100 if q[j]>0 else 169), -j))
        if (label, int(pos), int(prior), token_label, token) != ('L', len(history)-1, history[-1], 'T', independent):
            raise ValueError(f'position/logit-input/T75 mismatch at output {i}')
        if eos in history[len(expected_ids):]:
            raise ValueError('oracle continued after EOS')
        steps.append(dict(pos=int(pos), input_id=int(prior), output_id=token, float_logit_crc32_be=crc))
        history.append(token)
        seen.add(token)
    stop = 'EOS' if history[-1] == eos else 'CAP'
    if lines[-1] != f'D {stop}' or count > cap or (stop == 'CAP' and count != cap):
        raise ValueError('wrong terminal condition')
    return dict(prompt_ids=expected_ids, steps=steps, stop=stop)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path, help='retained b-ecz4 root')
    p.add_argument('visitor', type=Path, help='host-link receipt and ROM directory')
    p.add_argument('tokenizer', type=Path)
    p.add_argument('--cap', type=int, choices=range(1, 65), default=64, metavar='1..64')
    a = p.parse_args()
    root, candidate = a.archive.resolve(), a.visitor.resolve()
    base, export_path = root/'build_card/g5l2', root/'export/manifest.json'
    m = json.loads((base/'manifest.json').read_text())
    identity = json.loads((candidate/'build_identity.json').read_text())
    if (identity.get('host_only'), identity.get('vocab_size'), identity.get('base_rom_sha256')) != (True, 8192, m['rom_sha256']):
        raise ValueError('not the trained D640 8K visitor derived from this base')
    check(base/m['rom_file'], m['rom_sha256'])
    check(base/m['elf_file'], m['elf_sha256'])
    check(candidate/'e2e_decoder_v1.elf', identity['elf_sha256'])
    check(export_path, identity['trained_export_manifest_sha256'])
    export = json.loads(export_path.read_text())
    if export['tokenizer_sha256'] != identity['tokenizer_sha256']:
        raise ValueError('export/tokenizer identity mismatch')
    tok = Tokenizer.from_file(str(check(a.tokenizer, export['tokenizer_sha256'])))
    id_path = check(candidate/'controls.json', identity['id_map_sha256'])
    controls = {k: v['id'] for k,v in json.loads(id_path.read_text())['controls'].items()}
    rom = check(candidate/'e2e_decoder_v1.z64', identity['rom_sha256']).read_bytes()
    cart = identity['cart_layout']['visitor_tok.bin']
    asset = rom[cart['rom_offset']:cart['rom_offset']+cart['bytes']]
    if sha(asset) != identity['cart_tokenizer_sha256']:
        raise ValueError('wrong linked cart payload')
    assets = root/'host_assets_root/fsroot'
    for local, name in ((assets/'g3_rows.bin','g3_rows.bin'), (assets/'g3_router.bin','g3_router.bin'),
                        (assets.parent/'z3_head_host.bin','z3_head.bin')):
        check(local, export['files'][name]['sha256'])
    bank = check(root/'export/sol11_bank.bin', export['files']['sol11_bank.bin']['sha256'])
    shared = [check(base/name, export['files'][name]['sha256'])
              for name in ('engram_kv_fused.bin', 'engram_norms.bin')]
    cdir = base/'source/benchmarks/n64/e2e_decoder_v1'
    args = [base/'oracle/weights_full.bin', None, *shared, bank, base/'oracle/moe_experts.bin']
    env = dict(os.environ, T64_G3_ASSETS=str(assets))
    baseline_exe = base/'build/host_engram_replay_f576_g5r2'
    original = subprocess.check_output([baseline_exe, args[0], base/'oracle/prompts.bin', *args[2:]], env=env)
    if sha(original) != RETAINED_EXPECTED_SHA:
        raise ValueError('retained host replay does not reproduce the physical benchmark oracle')
    receipt = dict(rom_sha256=identity['rom_sha256'], elf_sha256=identity['elf_sha256'],
                   bank_sha256=export['files']['sol11_bank.bin']['sha256'], cart_sha256=sha(asset),
                   trained_export_manifest_sha256=file_sha(export_path),
                   retained_benchmark_oracle_sha256=sha(original),
                   host_model_source_sha256={k:file_sha(cdir/k) for k in ('host_engram_replay.c','e2e_core.c','host_binding.h')},
                   cpu_oracle_input_sha256={k.name:file_sha(k) for k in (args[0], args[-1], baseline_exe)},
                   cap=a.cap, prompts=[])
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        blob = work/'cart.bin'
        stage(a.tokenizer, identity['tokenizer_sha256'], work, id_path, identity['id_map_sha256'], blob)
        if blob.read_bytes() != asset:
            raise ValueError('staged and linked tokenizer bytes disagree')
        adapter = work/'replay.c'
        adapter.write_text(stage_host((cdir/'host_engram_replay.c').read_text()))
        exe = work/'visitor'
        defines = dict(E_F_CFG=576, E_D_CFG=640, E_LOOPS_CFG=4, X5V6_G=5, X5V6_R=2, X5V6_MOE_E=10,
                       X5V6_MOE_EXPERT=512, X5V6_MOE_ROUTER_GEMV=0, X5V6_A2=1, X5V6_CTX=256,
                       X5V6_VOCAB=8192, VISITOR_VOCAB_CFG=8192)
        subprocess.run(['cc', '-O2', '-std=c11', '-fno-fast-math', '-ffp-contract=off',
                        *[f'-D{k}={v}' for k,v in defines.items()], '-I'+str(cdir), '-I'+str(HERE), '-I'+str(work),
                        str(adapter), str(cdir/'e2e_core.c'), *[str(HERE/f'{src}.c') for src in
                        ('visitor_backend','visitor_template','visitor_cart_reader','visitor_cart_encode','t75_sampler')],
                        '-lm', '-o', str(exe)], check=True)
        for text in PROMPTS:
            args[1] = work/'prompt'
            args[1].write_bytes(text.encode('ascii'))
            ids = [controls['bos'], controls['user'], *tok.encode(text, add_special_tokens=False).ids,
                   controls['eot'], controls['assistant']]
            result = subprocess.run([exe, *args, blob, str(a.cap)], env=env, capture_output=True, check=True)
            receipt['prompts'].append(dict(text=text, **verify_result(result, ids, a.cap, controls['eos'], 8192)))
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
