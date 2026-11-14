#!/usr/bin/env python3
"""Build and explicitly run bounded host-only experiments against preserved G3 inputs."""
import argparse
import hashlib
import json
import tempfile
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARCHIVE = ROOT / 'codesign/binding_chain_750/lever9/build-off-direct-archive/g5l2'
SRC = ARCHIVE / 'source/benchmarks/n64/e2e_decoder_v1'
ASSETS = ARCHIVE / 'build/obj/fsroot'
FLAGS = ['-O2', '-std=c11', '-fno-fast-math', '-ffp-contract=off', '-DE_F_CFG=704',
         '-DE_LOOPS_CFG=4', '-DX5V6_G=5', '-DX5V6_R=2', '-DX5V6_MOE_E=10',
         '-DX5V6_MOE_EXPERT=640', '-DX5V6_MOE_ROUTER_GEMV=0', '-DX5V6_A2=1',
         '-DX5V6_VOCAB=16384', '-DX5V6_CTX=256']

def bound_eos():
    root = ROOT / 'experiments/g2b_tokenizer/p1_v1'
    def read(name, sha):
        data = (root / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError(f'{name} SHA-256 mismatch')
        return json.loads(data)
    mapping = read('id_map.json', '3757296ddc6931f471e28e7f010bb8b7177a0c19747f4e134678fedc0444f4d0')
    tokenizer = read('tokenizer.json', '21e89114cd76327fb4e310f298cd1b9942c6ddc57eb0d2217dbf992c6ed83f4c')
    control = mapping['controls']['eos']
    eos, token = control['id'], control['text']
    matching = [x for x in tokenizer['added_tokens'] if x['content'] == token and x['id'] == eos and x['special']]
    if type(eos) is not int or not 0 <= eos < 16384 or tokenizer['model']['vocab'].get(token) != eos or len(matching) != 1:
        raise ValueError('EOS control disagrees with bound tokenizer')
    return eos

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('component', 'verify', 'eos-check', 'resume', 'frontier', 'pair-resume'))
    parser.add_argument('--bank', type=Path, help='real Engram bank, required for verify, resume, frontier, and pair-resume')
    parser.add_argument('--timeout', type=float, default=30)
    parser.add_argument('--boundary', action='store_true', help='also test the actual end of resident context (verify only)')
    parser.add_argument('--controlled-boundary', action='store_true', help='test one remaining slot using teacher-forced history (verify only)')
    parser.add_argument('--lease-trace', action='store_true', help='emit actual selection traces for modeled leases (verify only)')
    parser.add_argument('--causality', action='store_true', help='trace actual next-route publication and selection order')
    args = parser.parse_args()
    if not 0 < args.timeout <= 120: parser.error('timeout must be >0 and <=120 seconds')
    if args.mode in ('verify', 'resume', 'frontier', 'pair-resume') and not args.bank: parser.error('verify, resume, frontier and pair-resume require --bank')
    if (args.boundary or args.controlled_boundary or args.lease_trace or args.causality) and args.mode != 'verify': parser.error('trace and boundary options require verify')
    if sum((args.boundary, args.controlled_boundary, args.lease_trace, args.causality)) > 1: parser.error('choose one trace or boundary option')
    program = {'component': 'component_check', 'verify': 'verify', 'eos-check': 'eos_check', 'resume': 'resume_check', 'frontier': 'frontier_check', 'pair-resume': 'pair_resume_check'}[args.mode]
    eos = bound_eos() if args.mode in ('verify', 'eos-check', 'resume', 'frontier', 'pair-resume') else None
    if eos is not None:
        print(f'tokenizer_bound_eos={eos} control_map=PROVISIONAL', flush=True)
    # Do not overwrite pre-existing binaries in this shared checkout.
    with tempfile.TemporaryDirectory(prefix='t64-two-position-') as tmp:
        binary = Path(tmp) / program
        if args.mode in ('resume', 'frontier', 'pair-resume'):
            import causality
            causality.pin_sources()
            verify = (HERE / 'verify.c').read_text()
            signature = 'int main(int argc,char **argv) {'
            if verify.count(signature) != 1: raise ValueError('verify entry point drift')
            (Path(tmp) / 'verify_for_resume.inc').write_text(verify.replace(signature, 'int t64_verify_main(int argc,char **argv) {', 1))
        compile_command = ['cc', *FLAGS, '-I' + str(SRC), '-I' + str(HERE), '-I' + tmp, str(HERE / (program + '.c'))]
        if args.mode in ('resume', 'frontier', 'pair-resume'): compile_command += ['-pthread']
        if args.mode != 'eos-check': compile_command += [str(SRC / 'e2e_core.c'), '-lm']
        subprocess.run([*compile_command, '-o', str(binary)], check=True, cwd=ROOT)
        command = [str(binary), '--run']
        if args.mode == 'eos-check': command = [str(binary), str(eos)]
        if args.mode in ('verify', 'resume', 'frontier', 'pair-resume'):
            command += [str(ARCHIVE / 'oracle/weights_full.bin'), str(ARCHIVE / 'oracle/prompts.bin'),
                        str(ARCHIVE / 'engram_kv_fused.bin'), str(ARCHIVE / 'engram_norms.bin'),
                        str(args.bank), str(ARCHIVE / 'oracle/moe_experts.bin'), str(eos)]
            if args.boundary: command.append('--boundary')
            if args.controlled_boundary: command.append('--controlled-boundary')
            if args.lease_trace: command.append('--lease-trace')
            if args.causality: command.append('--causality')
        env = dict(os.environ, T64_G3_ASSETS=str(ASSETS))
        proc = subprocess.Popen(command, cwd=ROOT, env=env, start_new_session=True)
        try:
            code = proc.wait(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, 9)
            print('Timed out; SIGKILL sent. A kernel-blocked read may take time to exit.', file=sys.stderr)
            return 124
        return code

if __name__ == '__main__':
    raise SystemExit(main())
