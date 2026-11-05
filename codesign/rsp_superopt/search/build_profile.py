"""Reuse the verifier's recorded native Ares ABI/link recipe, in a fresh directory."""
import argparse
import hashlib
import json
import platform
import subprocess
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--engine-dir', required=True)
    ap.add_argument('--outdir', required=True)
    ap.add_argument('--ares-root', default='/Volumes/NVM/AI_Coding_Projects/third-party/ares')
    a = ap.parse_args()
    out = Path(a.outdir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    record = json.loads((Path(a.engine_dir) / 'ares-build.json').read_text())
    cpu = subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string'], text=True).strip()
    if cpu != record['cpu'] or platform.machine() != record['machine']:
        raise RuntimeError('recorded Ares build is for a different host')
    src = Path(__file__).with_name('profile.cpp').resolve()
    cmd = [str(src) if x.endswith('/ares_bridge.cpp') else x for x in record['argv']]
    cmd[cmd.index('-o')+1] = str(out / 'profile.dylib')
    run = subprocess.run(cmd, cwd=Path(a.ares_root) / 'build_t64', capture_output=True, text=True)
    (out / 'build.stdout').write_text(run.stdout)
    (out / 'build.stderr').write_text(run.stderr)
    if run.returncode:
        raise RuntimeError(f'compiler exit {run.returncode}; see build.stderr')
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    record.update(argv=cmd, profile_source_sha256=sha(src), profile_sha256=sha(out / 'profile.dylib'))
    (out / 'build.json').write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps({'result':'built','cpu':cpu,'machine':platform.machine(),'native_flag':'-mcpu=native'}))


if __name__ == '__main__':
    main()
