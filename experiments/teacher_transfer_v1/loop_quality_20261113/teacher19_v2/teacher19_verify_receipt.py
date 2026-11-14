"""Stdlib-only admission/receipt checks for teacher19_v2 (staged next to the pinned source tree).

  tree     --root S --manifest M            staged tree file set == manifest entries under S (no extra/missing files)
  imports  --root S MODULE...               every module resolves to a file under S (run with `python -P -s`)
  receipt  --out DIR --run-id ID --root S --manifest M --expect-config JSON [--expect-input NAME=PATH]...
           verify the accepted sft_exec_record success receipt; prints the verified final.pt sha256 on stdout.
Exit 1 with a `reject:<reason>` line on stderr for anything failed, missing, mismatched, truncated or incomplete.
Weights are hashed once (final.pt); nothing is loaded.
"""
import argparse, hashlib, importlib, json, os, sys
from pathlib import Path


class Reject(Exception):
    pass


def need(cond, why):
    if not cond:
        raise Reject(why)


def sha_file(p, buf=1 << 24):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(buf), b''):
            h.update(c)
    return h.hexdigest()


def digest(parts):  # same chain primitive as sft_exec_record.digest
    h = hashlib.sha256()
    for p in parts:
        h.update(str(p).encode()); h.update(b'\0')
    return h.hexdigest()


def manifest(path):
    out = {}
    for ln in Path(path).read_text().splitlines():
        if ln.strip():
            sha, p = ln.split(None, 1)
            out[p.strip()] = sha
    return out


def cmd_tree(a):
    root = os.path.realpath(a.root)
    pins = {p for p in manifest(a.manifest) if p.startswith(root + os.sep)}
    need(pins, 'tree-no-pins')
    have = set()
    for d, _, fs in os.walk(root):
        for f in fs:
            have.add(os.path.join(d, f))
    need(have == pins, 'tree-drift extra=%s missing=%s' % (sorted(have - pins)[:3], sorted(pins - have)[:3]))


def cmd_imports(a):
    root = os.path.realpath(a.root) + os.sep
    for m in a.modules:
        mod = importlib.import_module(m)
        f = getattr(mod, '__file__', None)
        need(f and os.path.realpath(f).startswith(root), 'import-outside-staged-tree %s -> %s' % (m, f))


def jload(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        raise Reject('unreadable:' + Path(p).name)


def cmd_receipt(a):
    out = Path(a.out)
    root = os.path.realpath(a.root)
    pins = manifest(a.manifest)
    need(not (out / 'execution_failed.json').exists(), 'failed-receipt-present')
    for n in ('execution_record.json', 'execution_start.json', 'execution_batches.jsonl', 'final.pt'):
        need((out / n).is_file(), 'missing:' + n)
    rec, start = jload(out / 'execution_record.json'), jload(out / 'execution_start.json')
    need(rec.get('schema') == 'sft_execution_record_v1' and rec.get('success') is True, 'not-success-record')
    need(start.get('schema') == 'sft_execution_start_v1', 'bad-start-schema')
    need(rec.get('run_id') == a.run_id == start.get('run_id'), 'run-id-mismatch')
    need(sha_file(out / 'execution_start.json') == rec.get('start_sha256'), 'start-sha-mismatch')
    # staged source binding: trainer must have been run from, and every imported repo module must equal, the pinned staged tree
    argv = start.get('argv') or []
    need(argv and os.path.realpath(argv[0]) == os.path.join(root, 'experiments/g2b_sft_design/sft_open.py'), 'trainer-not-staged')
    srcs = start.get('sources') or {}
    need(srcs, 'no-source-identities')
    # multiprocessing aliases the entry module; it is not a second source.
    # Bind both names to the staged trainer rather than trusting their equality.
    if '__mp_main__' in srcs:
        trainer_sha = pins.get(os.path.join(root, 'experiments/g2b_sft_design/sft_open.py'))
        need(trainer_sha is not None and srcs.get('__main__') == trainer_sha
             and srcs['__mp_main__'] == trainer_sha, 'main-alias-unpinned-or-drift')
    for name, sha in srcs.items():
        rel = 'experiments/g2b_sft_design/sft_open.py' if name in ('__main__', '__mp_main__') else name.replace('.', '/') + '.py'
        p = os.path.join(root, rel)
        if p not in pins:
            p = os.path.join(root, name.replace('.', '/'), '__init__.py')
        need(pins.get(p) == sha, 'source-unpinned-or-drift:' + name)
    for must in ('experiments.g2b_sft_design.sft_exec_record', 'experiments.g2b_sft_design.templates'):
        need(must in srcs, 'source-missing:' + must)
    cfg = start.get('config') or {}
    for k, v in json.loads(a.expect_config).items():
        need(cfg.get(k) == v, 'config-mismatch:' + k)
    need(cfg.get('execution_record') is True and cfg.get('run_id') == a.run_id and not cfg.get('smoke'), 'config-run-id/smoke')
    for spec in a.expect_input:
        name, path = spec.split('=', 1)
        need(pins.get(path) is not None and (start.get('inputs') or {}).get(name, {}).get('sha256') == pins[path], 'input-mismatch:' + name)
    # counters + journal
    n = rec.get('nominal_updates')
    need(isinstance(n, int) and n > 0 and rec.get('completed_updates') == n == rec.get('attempted_updates'), 'incomplete-counters')
    need(n == (start['nominal_train_rows'] // cfg['batch']) * cfg['epochs'], 'nominal-updates-mismatch')
    need(rec.get('batches_sha256') == sha_file(out / 'execution_batches.jsonl'), 'journal-sha-mismatch')
    try:
        ev = [json.loads(x) for x in (out / 'execution_batches.jsonl').read_text().splitlines()]
    except ValueError:
        raise Reject('journal-truncated')
    need(len(ev) == 2 * n + 2, 'journal-length')
    need(ev[0] == {'ev': 'start', 'run_id': a.run_id, 'start_sha256': rec['start_sha256']}, 'journal-start-mismatch')
    need(ev[-1] == {'ev': 'final', 'completed': n}, 'journal-final-mismatch')
    chain = digest(['sft-order-v1', a.run_id])
    tot = {'main': dict(rows=0, labels=0, tokens=0), 'extra': dict(rows=0, labels=0, tokens=0)}
    for i in range(n):
        at, co = ev[1 + 2 * i], ev[2 + 2 * i]
        need(at.get('ev') == 'attempt' and co.get('ev') == 'complete' and at['step'] == co['step'] == i + 1 and at.get('rows') == cfg['batch'], 'journal-pairing:%d' % (i + 1))
        chain = digest([chain, i + 1, at['batch_digest']])
        need(co.get('chain') == chain, 'journal-chain:%d' % (i + 1))
        for s in tot:
            for k in tot[s]:
                tot[s][k] += co[s][k]
    need(chain == rec.get('order_chain'), 'order-chain-mismatch')
    need(tot['main'] == rec.get('main') and tot['extra'] == rec.get('extra'), 'totals-mismatch')
    need(tot['main']['rows'] + tot['extra']['rows'] == n * cfg['batch'], 'rows-mismatch')
    need(tot['extra']['rows'] > 0 and (start.get('nominal_extra_rows') or 0) > 0, 'extra-records-not-exercised')
    fin = out / 'final.pt'
    need(fin.stat().st_size == rec.get('final_pt_bytes'), 'final-size-mismatch')
    sha = sha_file(fin)
    need(sha == rec.get('final_pt_sha256'), 'final-sha-mismatch')
    print(sha)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    t = sp.add_parser('tree'); t.add_argument('--root', required=True); t.add_argument('--manifest', required=True); t.set_defaults(f=cmd_tree)
    i = sp.add_parser('imports'); i.add_argument('--root', required=True); i.add_argument('modules', nargs='+'); i.set_defaults(f=cmd_imports)
    r = sp.add_parser('receipt')
    for k in ('--out', '--run-id', '--root', '--manifest', '--expect-config'):
        r.add_argument(k, required=True)
    r.add_argument('--expect-input', action='append', default=[]); r.set_defaults(f=cmd_receipt)
    a = ap.parse_args(argv)
    try:
        a.f(a)
    except Reject as e:
        print('reject:' + str(e), file=sys.stderr)
        return 1
    except (KeyError, TypeError, ValueError, IndexError, OSError) as e:
        print('reject:malformed:%s:%s' % (type(e).__name__, e), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
