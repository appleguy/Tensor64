#!/usr/bin/env python3
"""Build HOST references only, never a ROM; all outputs stay in this directory."""
from pathlib import Path
import hashlib, json, subprocess, sys

HERE = Path(__file__).resolve().parent
flags = ['-std=c11','-O2','-fno-fast-math','-ffp-contract=off','-Wall','-Wextra','-Werror']
if '--sanitize' in sys.argv:
    # UBSan shared library can be loaded into Python; ASan is a standalone smoke below.
    flags += ['-fsanitize=undefined','-fno-sanitize-recover=all']
output = HERE / ('libn7_ubsan.dylib' if '--sanitize' in sys.argv else 'libn7.dylib')
cmd = ['clang',*flags,'-dynamiclib','-o',str(output),*[str(HERE/p) for p in
       ['skip.c','vendor/head_argmax.c','vendor/gemv_i4.c','vendor/norm_quant.c']]]
subprocess.run(cmd,check=True,cwd=HERE)
receipt={'label':'HOST; UNCLEAN','command':cmd,'compiler':subprocess.check_output(['clang','--version'],text=True),
         'residuals':['HOST native build only; no ROM, execution parity or physical timing claim',
                      'Model ABI and workload limitations are in ABI_AND_BOUNDS.md'],
         'binary_sha256':hashlib.sha256(output.read_bytes()).hexdigest()}
(HERE/'results'/('build_ubsan.json' if '--sanitize' in sys.argv else 'build.json')).write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt,indent=2))
