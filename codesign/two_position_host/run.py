#!/usr/bin/env python3
"""Build and explicitly run bounded host-only experiments against preserved G3 inputs."""
import argparse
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

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('component', 'verify'))
    parser.add_argument('--bank', type=Path, help='real Engram bank, required for verify')
    parser.add_argument('--timeout', type=float, default=30)
    parser.add_argument('--boundary', action='store_true', help='also test the actual end of resident context (verify only)')
    args = parser.parse_args()
    if not 0 < args.timeout <= 120: parser.error('timeout must be >0 and <=120 seconds')
    if args.mode == 'verify' and not args.bank: parser.error('verify requires --bank')
    if args.boundary and args.mode != 'verify': parser.error('--boundary requires verify')
    program = 'component_check' if args.mode == 'component' else 'verify'
    binary = HERE / program
    subprocess.run(['cc', *FLAGS, '-I' + str(SRC), str(HERE / (program + '.c')),
                    str(SRC / 'e2e_core.c'), '-lm', '-o', str(binary)], check=True, cwd=ROOT)
    command = [str(binary), '--run']
    if args.mode == 'verify':
        command += [str(ARCHIVE / 'oracle/weights_full.bin'), str(ARCHIVE / 'oracle/prompts.bin'),
                    str(ARCHIVE / 'engram_kv_fused.bin'), str(ARCHIVE / 'engram_norms.bin'),
                    str(args.bank), str(ARCHIVE / 'oracle/moe_experts.bin')]
        if args.boundary: command.append('--boundary')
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
