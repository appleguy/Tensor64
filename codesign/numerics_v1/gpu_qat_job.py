"""Render a GPU0 FIFO validation job; caller atomically enqueues the output."""
import argparse
import base64
from pathlib import Path


def render(root, files, cases, methods, cols, dev_name=None):
    if not root.startswith('E:\\Tensor64\\') or any(c in root for c in "'\r\n"):
        raise ValueError('invalid output root')
    allowed = {'cuda_qat.py', 'shared_qat.py', 'benchmark_cuda_qat.py', 'validate_cuda_qat_log.py'}
    if set(files) != allowed: raise ValueError('exact module set required')
    if not cases or not methods or not cols or any(not isinstance(c, int) or c <= 0 for c in cols):
        raise ValueError('invalid cases/methods/columns')
    if any(not x.replace('_', '').replace('-', '').isalnum() for x in cases + methods):
        raise ValueError('unsafe argument')
    if (dev_name is None) != ('dev' not in cases): raise ValueError('DEV case mismatch')
    if cases != [f'random-{c}' for c in cols] + (['dev'] if dev_name is not None else []):
        raise ValueError('case list must match requested columns')
    supported = {'linear_fp64_ste', 'linear_batched_fp64_ste', 'linear_int8_ste', 'linear_chunk_ste'}
    if not set(methods) <= supported: raise ValueError('unknown method')
    lines = ['# GPU0_QUEUE_NEED_BYTES=1073741824',
             "$ErrorActionPreference='Stop'; $env:CUDA_VISIBLE_DEVICES='0'; $env:CUDA_DEVICE_ORDER='PCI_BUS_ID'",
             f"$root='{root}'; $mod=\"$root\\codesign\\numerics_v1\"; New-Item -ItemType Directory -Force $mod | Out-Null"]
    for name, content in sorted(files.items()):
        encoded = base64.b64encode(content).decode('ascii')
        lines.append(f'[IO.File]::WriteAllBytes("$mod\\{name}", [Convert]::FromBase64String(\'{encoded}\'))')
    if dev_name is not None:
        encoded = base64.b64encode(dev_name).decode('ascii')
        lines.append(f'[IO.File]::WriteAllBytes("$root\\dev.pt", [Convert]::FromBase64String(\'{encoded}\'))')
    python = "'T:\\z-scratch\\t64q1\\torch_upgrade_20261020\\venv\\Scripts\\python.exe'"
    options = '--methods ' + ' '.join(methods) + ' --cols ' + ' '.join(map(str, cols))
    if dev_name is not None: options += ' --dev-rows "$root\\dev.pt"'
    lines.extend(['$env:PYTHONPATH=$root',
                  f'& {python} -m codesign.numerics_v1.benchmark_cuda_qat {options} *> "$root\\results.log"',
                  "if($LASTEXITCODE -ne 0){throw 'GPU benchmark failed'}",
                  f'& {python} -m codesign.numerics_v1.validate_cuda_qat_log "$root\\results.log" --cases {" ".join(cases)} --methods {" ".join(methods)}' + (' --require-dev' if dev_name is not None else ''),
                  "if($LASTEXITCODE -ne 0){throw 'GPU benchmark evidence incomplete'}"])
    return '\n'.join(lines) + '\n'


def main():
    p = argparse.ArgumentParser(); p.add_argument('--root', required=True); p.add_argument('--output', required=True)
    p.add_argument('--methods', nargs='+', required=True); p.add_argument('--cols', nargs='+', type=int, required=True); p.add_argument('--dev')
    a = p.parse_args(); here = Path(__file__).parent
    names = ('cuda_qat.py', 'shared_qat.py', 'benchmark_cuda_qat.py', 'validate_cuda_qat_log.py')
    files = {name: (here / name).read_bytes() for name in names}
    cases = [f'random-{c}' for c in a.cols] + (['dev'] if a.dev else [])
    Path(a.output).write_text(render(a.root, files, cases, a.methods, a.cols, Path(a.dev).read_bytes() if a.dev else None), encoding='utf-8')


if __name__ == '__main__': main()
