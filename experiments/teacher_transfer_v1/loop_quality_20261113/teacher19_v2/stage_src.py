"""Build the teacher19_v2 T-only source snapshot, pinned manifest and rendered recipe (CPU, stdlib only).

  closure --repo R ROOT.py...   static import closure (over-approximation) of repo modules reachable from ROOT.py files
  build   --repo R --list L --parent DIR --v1-manifest M1 --template X --out-dir O
          deterministic tar of the listed sources + package markers + receipt verifier; manifest = staged-file pins
          (S/<rel>) + the v1 input pins (E/code source lines dropped); recipe = template with S and self/manifest digests.
The tar is extracted by the operator into a NEW directory S (mkdir, never overwrite); see teacher_next.md.
"""
import argparse, ast, hashlib, io, os, re, sys, tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOP = ('experiments', 'scripts', 'codesign', 'tools', 'benchmarks')
MARKERS = ('experiments', 'scripts', 'codesign')  # regular packages so a site-packages `scripts` etc. cannot shadow the staged tree
E_CODE = '/srv/wrx-windows/E/Tensor64/b-vi34-sft/code/'


def _mod_file(repo, m):
    p = repo / Path(*m.split('.'))
    if p.with_suffix('.py').exists():
        return p.with_suffix('.py')
    if (p / '__init__.py').exists():
        return p / '__init__.py'


def closure(repo, roots):
    repo = Path(repo); seen = set(); stack = [Path(r) for r in roots]
    while stack:
        f = stack.pop()
        if f in seen:
            continue
        seen.add(f)
        pkg = f.parent.parts
        for n in ast.walk(ast.parse((repo / f).read_text())):
            names = []
            if isinstance(n, ast.Import):
                names = [a.name for a in n.names]
            elif isinstance(n, ast.ImportFrom):
                base = '.'.join(list(pkg[:len(pkg) - n.level + 1]) + ([n.module] if n.module else [])) if n.level else (n.module or '')
                names = [base] + [base + '.' + a.name for a in n.names]
            for m in names:
                if m.split('.')[0] in TOP:
                    g = _mod_file(repo, m)
                    if g:
                        stack.append(g.relative_to(repo))
    return sorted(str(p) for p in seen)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def members(repo, rel_list, verifier):
    files = {r: (Path(repo) / r).read_bytes() for r in rel_list}
    for t in MARKERS:
        files.setdefault(t + '/__init__.py', b'')
    files['teacher19_verify_receipt.py'] = Path(verifier).read_bytes()
    return dict(sorted(files.items()))


def tree_id(files):
    return sha(''.join('%s %s\n' % (sha(v), k) for k, v in files.items()).encode())[:8]


def write_tar(files, out):
    with tarfile.open(out, 'w') as tf:
        for k, v in files.items():
            ti = tarfile.TarInfo(k); ti.size = len(v); ti.mode = 0o644; ti.mtime = 0; ti.uname = ti.gname = ''
            tf.addfile(ti, io.BytesIO(v))


def render(files, S, v1_manifest, template):
    lines = ['%s  %s/%s' % (sha(v), S, k) for k, v in files.items()]
    keep = [l for l in Path(v1_manifest).read_text().splitlines() if l.strip() and E_CODE not in l]
    mtext = '\n'.join(lines + keep) + '\n'
    body = Path(template).read_text().replace('@S@', S).replace('@EXPECTED_MANIFEST@', sha(mtext.encode()))
    norm = ''.join(x for x in body.splitlines(keepends=True) if not x.startswith('EXPECTED_SELF='))
    return mtext, body.replace('@EXPECTED_SELF@', sha(norm.encode()))


def main(argv=None):
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='cmd', required=True)
    c = sp.add_parser('closure'); c.add_argument('--repo', required=True); c.add_argument('roots', nargs='+')
    b = sp.add_parser('build')
    for k in ('--repo', '--list', '--parent', '--v1-manifest', '--template', '--out-dir'):
        b.add_argument(k, required=True)
    b.add_argument('--verifier', default=str(HERE / 'teacher19_verify_receipt.py'))
    a = ap.parse_args(argv)
    if a.cmd == 'closure':
        print('\n'.join(closure(a.repo, a.roots))); return 0
    rel = [x for x in Path(a.list).read_text().split() if x]
    files = members(a.repo, rel, a.verifier)
    S = '%s/code-t19v2-%s' % (a.parent.rstrip('/'), tree_id(files))
    mtext, recipe = render(files, S, a.v1_manifest, a.template)
    o = Path(a.out_dir); o.mkdir(parents=True, exist_ok=True)
    write_tar(files, o / 'teacher19_v2.src.tar')
    (o / 'teacher19_v2.manifest').write_text(mtext); (o / 'teacher19_v2.sh').write_text(recipe)
    print('S=%s files=%d manifest=%s recipe=%s' % (S, len(files), sha(mtext.encode()), sha(recipe.encode())))
    return 0


if __name__ == '__main__':
    sys.exit(main())
