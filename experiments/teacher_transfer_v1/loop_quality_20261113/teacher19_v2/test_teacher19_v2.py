"""Real teacher19_v2 recipe admission + receipt verification on CPU: real staged tree (stage_src.build), real recorder and
verifier, stubbed heavy commands (train/export/panel log to HEAVY and never touch a GPU or weights)."""
import json, os, pathlib, shutil, subprocess, sys, tarfile
import pytest

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(HERE))
import stage_src, teacher19_verify_receipt as ver  # noqa: E402

STUB_TRAINER = r'''
import json, os, sys
from pathlib import Path
from experiments.g2b_sft_design import sft_exec_record as r, sft_open  # real staged helper + trainer module (import only)
av = [x for x in sys.argv[1:] if x not in ('--compile', '--execution-record')]
a = dict(zip(av[0::2], av[1::2]))
out, run, S = Path(a['--out']), a['--run-id'], os.environ['PYTHONPATH']
N, B = 3, 32
train = [{'id': 'm%d' % i, 'labels': 10, 'tokens': 20} for i in range(N * B + 5)]
extra = [w for w in train if int(w['id'][1:]) % 4 == 0]
rec = r.Recorder(out, run)
cfg = {'seed': 19, 'epochs': 1, 'batch': 32, 'micro': 16, 'lr': 5e-5, 'warmup': 8, 'compile': True, 'device': 'cuda:0', 'base_sha': a['--base-sha'],
       'out': a['--out'], 'execution_record': True, 'run_id': run, 'smoke': False}
inputs = {k: r.input_identity(a[f]) for k, f in (('tokenizer', '--tokenizer'), ('records', '--records'), ('extra_records', '--extra-records'), ('base', '--base'))}
sources = r.source_identities(S)
alias = os.environ.get('STUB_ALIAS', '')
trainer = S + '/experiments/g2b_sft_design/sft_open.py'
if alias:
    pinned = r.file_sha(trainer)
    sources['__main__'] = pinned
    sources['__mp_main__'] = pinned
    if alias == 'missing_main': del sources['__main__']
    elif alias == 'bad_alias': sources['__mp_main__'] = '0' * 64
    elif alias == 'bad_main': sources['__main__'] = '0' * 64
    elif alias == 'both_wrong': sources['__main__'] = sources['__mp_main__'] = '0' * 64
    elif alias == 'unknown_alias': sources['__mp_main_extra__'] = pinned
    elif alias == 'wrong_argv': trainer = S + '/other.py'
rec.start([trainer] + sys.argv[1:], cfg, inputs, sources, {}, train, {id(w) for w in extra})
rec.epoch_begin(0)
mode = os.environ.get('STUBMODE', 'ok')
for s in range(N):
    batch = train[s * B:(s + 1) * B]
    rec.attempt(s, 0, batch)
    if mode == 'crash' and s == 1:
        rec.fail(RuntimeError('boom')); sys.exit(3)
    if mode == 'incomplete' and s == N - 1:
        break
    rec.complete(s)
(out / 'final.pt').write_bytes(b'toy-weights')
if mode != 'incomplete':
    rec.finish(N)
'''

def mutate(out, how):
    p = lambda n: out / n
    rj = json.loads(p('execution_record.json').read_text()) if p('execution_record.json').exists() else None
    wr = lambda d: p('execution_record.json').write_text(json.dumps(d, sort_keys=True, indent=1))
    if how == 'final_bytes': p('final.pt').write_bytes(b'toy-weightX')
    elif how == 'final_missing': p('final.pt').unlink()
    elif how == 'record_missing': p('execution_record.json').unlink()
    elif how == 'failed_marker': p('execution_failed.json').write_text('{}')
    elif how == 'not_success': rj['success'] = False; wr(rj)
    elif how == 'run_id': rj['run_id'] = 'other'; wr(rj)
    elif how == 'counters': rj['completed_updates'] -= 1; wr(rj)
    elif how == 'nominal': rj['nominal_updates'] += 1; rj['completed_updates'] += 1; rj['attempted_updates'] += 1; wr(rj)
    elif how == 'final_sha': rj['final_pt_sha256'] = '0' * 64; wr(rj)
    elif how == 'start_tamper': p('execution_start.json').write_text(p('execution_start.json').read_text().replace('seed', 'sEed', 1))
    elif how == 'journal_truncated': p('execution_batches.jsonl').write_text(''.join(p('execution_batches.jsonl').read_text().splitlines(True)[:-3]))
    elif how == 'journal_tamper_keep_sha':
        t = p('execution_batches.jsonl').read_text().replace('"rows": 32', '"rows": 31', 1); p('execution_batches.jsonl').write_text(t)
        rj['batches_sha256'] = ver.sha_file(p('execution_batches.jsonl')); wr(rj)
    elif how == 'start_swapped':  # a different but internally consistent start file
        s = json.loads(p('execution_start.json').read_text()); s['run_id'] = 'x'; p('execution_start.json').write_text(json.dumps(s))
    elif how == 'source_drift':
        s = json.loads(p('execution_start.json').read_text()); k = sorted(s['sources'])[0]; s['sources'][k] = '1' * 64
        t = json.dumps(s, sort_keys=True, indent=1); p('execution_start.json').write_text(t)
        import hashlib; rj['start_sha256'] = hashlib.sha256(t.encode()).hexdigest(); wr(rj)
    else: raise AssertionError(how)

class Env:
    def __init__(self, tmp):
        self.root = tmp; self.T = tmp / 'T'; self.E = tmp / 'E'; self.TOK = tmp / 'TOK'
        self.Q = self.T / 'seeds/quality-queue-19-v2'; self.QL = self.T / 'seeds/quality-queue-19'
        for d in (self.Q, self.QL, self.E / 'out-C1', self.TOK): d.mkdir(parents=True)
        files = {self.E / 'out-C1/final.pt': 'base', self.TOK / 'tokenizer.json': 'tok', self.TOK / 'architecture.json': 'arch', self.E / 'admitted.jsonl': 'adm',
                 self.E / 'sq-qwen.jsonl': 'qw', self.E / 'sq-nemo.jsonl': 'ne', self.E / 's4_replay3k.jsonl': 'rp', self.T / 'sft_panel_x.py': 'pass',
                 self.T / 'loop_eval_questions.jsonl': 'q'}
        for f, t in files.items(): f.write_text(t)
        self.base_sha = ver.sha_file(self.E / 'out-C1/final.pt')
        v1 = tmp / 'v1.manifest'; v1.write_text(''.join('%s  %s\n' % (ver.sha_file(f), f) for f in files))
        lst = [x for x in (HERE / 'teacher19_v2.sources').read_text().split() if x]
        self.files = stage_src.members(REPO, lst, HERE / 'teacher19_verify_receipt.py')
        self.S = '%s/code-t19v2-%s' % (self.T, stage_src.tree_id(self.files))
        tpl = (HERE / 'teacher19_v2.sh.in').read_text()
        for old, new in (('/srv/wrx-windows/E/Tensor64/b-vi34-sft', self.E), ('/srv/wrx-windows/T/Tensor64/b-vi34-sqresume', self.T),
                         ('/srv/wrx-windows/E/Tensor64/g2b-prod-frozen', self.TOK), ('/home/tech/t64-venv/bin/python', tmp / 'fakepy'),
                         ('d2c5f28b36aac9baace74e9ffd6e8d3e099585b895ad59031da2966c5331d444', self.base_sha), ('nvidia-smi', 'nvsmi')):
            tpl = tpl.replace(old, str(new))
        (tmp / 'tpl').write_text(tpl)
        mtext, recipe = stage_src.render(self.files, self.S, v1, tmp / 'tpl')
        (self.Q / 'teacher19_v2.manifest').write_text(mtext); self.script = tmp / 'teacher19_v2.sh'; self.script.write_text(recipe)
        tar = tmp / 's.tar'; stage_src.write_tar(self.files, tar); pathlib.Path(self.S).mkdir()
        with tarfile.open(tar) as tf: tf.extractall(self.S)
        (tmp / 'stub_trainer.py').write_text(STUB_TRAINER)
        self.log = tmp / 'HEAVY'
        (tmp / 'fakepy').write_text(f'''#!/bin/bash
for a in "$@"; do case $a in *teacher19_verify_receipt.py) exec {sys.executable} "$@";; esac; done
case "$*" in
 *sft_open.py*) echo train >> {self.log}; exec {sys.executable} {tmp}/stub_trainer.py "${{@:4}}";;
 *export_g3_checkpoint*) echo export >> {self.log}; mkdir -p exp-sqqwen19;;
 *sft_panel_x.py*) echo panel >> {self.log}; o=; while [ $# -gt 0 ]; do [ "$1" = --out ] && o=$2; shift; done; mkdir -p $o; echo {{}} > $o/summary.json; for i in $(seq 400); do echo {{}}; done > $o/generations.jsonl;;
 *) echo "unexpected: $*" >&2; exit 99;;
esac
''')
        (tmp / 'fakepy').chmod(0o755)
        (tmp / 'bin').mkdir()
        if not shutil.which('sha256sum'): (tmp / 'bin/sha256sum').write_text('#!/bin/sh\nexec shasum -a 256 "$@"\n'); (tmp / 'bin/sha256sum').chmod(0o755)
        (tmp / 'bin/df').write_text('#!/bin/sh\nprintf "h\\nfs 1 2 50000000 0 /\\n"\n'); (tmp / 'bin/df').chmod(0o755)
        (tmp / 'bin/nvsmi').write_text('#!/bin/sh\n[ "$SMI" = fail ] && exit 9\ncase "$*" in *--query-gpu=uuid*) echo GPU-abcd-1234;; *) [ "$SMI" = occupied ] && echo GPU-abcd-1234;; esac\nexit 0\n'); (tmp / 'bin/nvsmi').chmod(0o755)
        for a in ('sqce', 'sqmix'):
            for s in range(15, 19):
                (self.T / f'seeds/{a}{s}.loopdone').touch(); d = self.T / f'seeds/loop-{a}{s}'; d.mkdir(); (d / 'summary.json').write_text('{}'); (d / 'generations.jsonl').write_text('{}\n' * 400)
    def run(self, gpu='0', arm='sqqwen', flags=('--lease-confirmed', '--notify-verified'), **env):
        e = dict(os.environ, PATH=str(self.root / 'bin') + os.pathsep + os.environ['PATH'], **{'SMI': '', **env})
        return subprocess.run(['bash', str(self.script), gpu, arm, *flags], env=e, capture_output=True, text=True, cwd=self.root)
    def heavy(self): return self.log.read_text().split() if self.log.exists() else []
    def status(self): return [p.read_text() for p in (self.Q / 'attempts').glob('*/status')]

@pytest.fixture
def env(tmp_path): return Env(tmp_path)

def test_valid_run_executes_staged_stub_and_loopdone(env):
    r = env.run(); assert r.returncode == 0, r.stderr
    assert env.heavy() == ['train', 'export', 'panel', 'panel', 'panel'] and (env.T / 'seeds/sqqwen19.loopdone').exists()
    out = env.T / 'out-sqqwen19'; rec = json.loads((out / 'execution_record.json').read_text())
    assert (out / 'final.sha').read_text().strip() == rec['final_pt_sha256'] == ver.sha_file(out / 'final.pt') and rec['success']
    assert rec['run_id'].startswith('t19v2.sqqwen.seed19.sqqwen19.gpu0.') and env.status() == ['SUCCESS\n']
    assert not (env.QL / 'gpu0.lock').exists() and (env.T / 'seeds/claim-sqqwen19').exists()

def test_pinned_multiprocessing_alias_passes_real_receipt_gate(env):
    result = env.run(STUB_ALIAS='valid')
    assert result.returncode == 0, result.stderr
    assert env.heavy() == ['train', 'export', 'panel', 'panel', 'panel']
    out = env.T / 'out-sqqwen19'
    start = json.loads((out / 'execution_start.json').read_text())
    pinned = ver.sha_file(pathlib.Path(env.S) / 'experiments/g2b_sft_design/sft_open.py')
    assert start['sources']['__main__'] == start['sources']['__mp_main__'] == pinned
    assert (env.T / 'seeds/sqqwen19.loopdone').exists()

@pytest.mark.parametrize('alias,why', [
    ('missing_main', 'main-alias-unpinned-or-drift'),
    ('bad_alias', 'main-alias-unpinned-or-drift'),
    ('bad_main', 'main-alias-unpinned-or-drift'),
    ('both_wrong', 'main-alias-unpinned-or-drift'),
    ('unknown_alias', 'source-unpinned-or-drift:__mp_main_extra__'),
    ('wrong_argv', 'trainer-not-staged')])
def test_invalid_main_alias_blocks_export_and_panels(env, alias, why):
    result = env.run(STUB_ALIAS=alias)
    assert result.returncode != 0 and why in result.stderr, result.stderr
    assert env.heavy() == ['train']
    assert not (env.T / 'seeds/sqqwen19.loopdone').exists()
    assert env.status()[0].startswith('ERROR')

@pytest.mark.parametrize('flags', [('--lease-confirmed',), ('--notify-verified', '--lease-confirmed'), ('--lease-confirmed', '--notify-verified', 'x')])
def test_lease_and_notify_attestations_required(env, flags):
    assert env.run(flags=flags).returncode == 2 and env.heavy() == [] and not (env.T / 'seeds/claim-sqqwen19').exists()

@pytest.mark.parametrize('how,why', [
    ('delete_helper', 'input-drift'), ('edit_helper', 'input-drift'), ('edit_trainer', 'input-drift'), ('delete_verifier', 'source-tree-drift|input-drift'),
    ('extra_py', 'source-tree-drift'), ('extra_marker_removed', 'input-drift'), ('manifest_edit', 'manifest-drift'), ('recipe_edit', 'recipe-drift'), ('input_edit', 'input-drift')])
def test_source_manifest_drift_refuses_before_any_heavy_command(env, how, why):
    S = pathlib.Path(env.S); h = S / 'experiments/g2b_sft_design/sft_exec_record.py'
    if how == 'delete_helper': h.unlink()
    elif how == 'edit_helper': h.write_text(h.read_text() + '\n# drift\n')
    elif how == 'edit_trainer': (S / 'experiments/g2b_sft_design/sft_open.py').write_text('raise SystemExit(0)\n')
    elif how == 'delete_verifier': (S / 'teacher19_verify_receipt.py').unlink()
    elif how == 'extra_py': (S / 'experiments/g2b_sft_design/shadow.py').write_text('x=1\n')
    elif how == 'extra_marker_removed': (S / 'scripts/__init__.py').unlink()
    elif how == 'manifest_edit': (env.Q / 'teacher19_v2.manifest').write_text((env.Q / 'teacher19_v2.manifest').read_text() + '\n')
    elif how == 'recipe_edit': env.script.write_text(env.script.read_text() + '\n#x\n')
    elif how == 'input_edit': (env.E / 's4_replay3k.jsonl').write_text('changed')
    r = env.run(); import re
    assert r.returncode != 0 and re.search(why, r.stderr), r.stderr
    assert env.heavy() == [] and not (env.T / 'seeds/claim-sqqwen19').exists() and not (env.QL / 'gpu0.lock').exists() and env.status()[0].startswith('ERROR')

def test_old_e_code_dependency_is_gone(env):
    text = env.script.read_text(); assert '$E/code' not in text and 'PYTHONPATH=$E' not in text
    assert 'b-vi34-sft/code' not in (env.Q / 'teacher19_v2.manifest').read_text()

def test_import_resolution_is_the_staged_tree_not_site_packages(env, tmp_path):
    other = tmp_path / 'other'; (other / 'experiments').mkdir(parents=True)
    r = subprocess.run([sys.executable, '-P', '-s', str(pathlib.Path(env.S) / 'teacher19_verify_receipt.py'), 'imports', '--root', str(other), 'experiments.g2b_sft_design.templates'],
                       env=dict(os.environ, PYTHONPATH=env.S, PYTHONDONTWRITEBYTECODE='1'), capture_output=True, text=True)
    assert r.returncode == 1 and 'import-outside-staged-tree' in r.stderr
    r = subprocess.run([sys.executable, '-P', '-s', str(pathlib.Path(env.S) / 'teacher19_verify_receipt.py'), 'imports', '--root', env.S, 'scripts.x5v6_moe', 'experiments.g2b_sft_design.sft_exec_record'],
                       env=dict(os.environ, PYTHONPATH=env.S, PYTHONDONTWRITEBYTECODE='1'), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr

@pytest.mark.parametrize('how,why', [
    ('final_bytes', 'final-size|final-sha'), ('final_missing', 'missing:final.pt'), ('record_missing', 'missing:execution_record'), ('failed_marker', 'failed-receipt'),
    ('not_success', 'not-success'), ('run_id', 'run-id-mismatch'), ('counters', 'incomplete-counters'), ('nominal', 'nominal-updates|incomplete|journal'), ('final_sha', 'final-sha-mismatch'),
    ('start_tamper', 'start-sha-mismatch'), ('journal_truncated', 'journal-sha-mismatch'), ('journal_tamper_keep_sha', 'journal-chain|totals|journal-pairing'),
    ('start_swapped', 'run-id-mismatch|start-sha-mismatch'), ('source_drift', 'source-unpinned-or-drift')])
def test_corrupt_receipt_blocks_export_panels_and_loopdone(env, how, why):
    import re
    r = env.run(); assert r.returncode == 0
    out = env.T / 'out-sqqwen19'; run = json.loads((out / 'execution_record.json').read_text())['run_id']; mutate(out, how)
    # re-run the post-training check exactly as the recipe does
    p = subprocess.run([sys.executable, '-P', '-s', str(pathlib.Path(env.S) / 'teacher19_verify_receipt.py'), 'receipt', '--out', str(out), '--run-id', run, '--root', env.S,
                        '--manifest', str(env.Q / 'teacher19_v2.manifest'), '--expect-config', json.dumps({'seed': 19, 'batch': 32, 'epochs': 1}),
                        '--expect-input', f'extra_records={env.E}/s4_replay3k.jsonl'], capture_output=True, text=True)
    assert p.returncode == 1 and re.search(why, p.stderr), p.stderr

@pytest.mark.parametrize('mode', ['crash', 'incomplete'])
def test_failed_or_incomplete_training_stops_before_export(env, mode):
    r = env.run(STUBMODE=mode)
    assert r.returncode != 0 and env.heavy() == ['train'] and not (env.T / 'seeds/sqqwen19.loopdone').exists()
    assert env.status()[0].startswith('ERROR') and not (env.QL / 'gpu0.lock').exists() and not (env.T / 'out-sqqwen19/final.sha').exists()
    assert (mode == 'crash') == (env.T / 'out-sqqwen19/execution_failed.json').exists()

def test_config_and_input_mismatch_rejected(env):
    assert env.run(STUBMODE='ok').returncode == 0
    out = env.T / 'out-sqqwen19'; run = json.loads((out / 'execution_record.json').read_text())['run_id']
    base = ['receipt', '--out', str(out), '--run-id', run, '--root', env.S, '--manifest', str(env.Q / 'teacher19_v2.manifest')]
    def go(cfg, *inp):
        a = [sys.executable, '-P', '-s', str(pathlib.Path(env.S) / 'teacher19_verify_receipt.py'), *base, '--expect-config', json.dumps(cfg)]
        for i in inp: a += ['--expect-input', i]
        return subprocess.run(a, capture_output=True, text=True)
    assert go({'seed': 19}).returncode == 0
    assert 'config-mismatch:seed' in go({'seed': 20}).stderr
    assert 'input-mismatch:records' in go({}, f'records={env.E}/sq-nemo.jsonl').stderr   # wrong arm's records
    assert go({}, f'records={env.E}/sq-qwen.jsonl').returncode == 0

def test_collisions_gpu_and_v1_lock_shared(env):
    (env.QL / 'gpu0.lock').mkdir()  # a v1 lock blocks v2 on the same GPU
    r = env.run(); assert 'gpu-claim-exists' in r.stderr and env.heavy() == []
    (env.QL / 'gpu0.lock').rmdir(); (env.T / 'out-sqqwen19').mkdir()
    assert 'collision out-sqqwen19' in env.run().stderr and env.heavy() == []
    shutil.rmtree(env.T / 'out-sqqwen19'); (env.T / 'seeds/claim-sqqwen19').mkdir()
    assert 'item-claim-exists' in env.run().stderr and env.heavy() == []

def test_prior_pair_space_vacancy_gates_preserved(env):
    (env.T / 'seeds/loop-sqmix17/generations.jsonl').write_text('{}\n')
    assert 'incomplete' in env.run().stderr
    (env.T / 'seeds/loop-sqmix17/generations.jsonl').write_text('{}\n' * 400)
    (env.root / 'bin/df').write_text('#!/bin/sh\nprintf "h\\nfs 1 2 100 0 /\\n"\n')
    assert 'space below 40GB' in env.run().stderr
    (env.root / 'bin/df').write_text('#!/bin/sh\nprintf "h\\nfs 1 2 50000000 0 /\\n"\n')
    assert 'gpu-occupied' in env.run(SMI='occupied').stderr and 'gpu-query-failed' in env.run(SMI='fail').stderr and env.heavy() == []
    assert env.run('2').returncode == 2

def test_staging_is_deterministic_and_closure_covered(tmp_path):
    lst = (HERE / 'teacher19_v2.sources').read_text().split()
    got = set(stage_src.closure(REPO, ['experiments/g2b_sft_design/sft_open.py', 'experiments/g2b_sft_design/export_g3_checkpoint.py', 'codesign/numerics_v1/g3_cuda_qat.py']))
    assert {g for g in got if 'e3_mellum' not in g} <= set(lst)
    a, b = stage_src.members(REPO, lst, HERE / 'teacher19_verify_receipt.py'), stage_src.members(REPO, lst, HERE / 'teacher19_verify_receipt.py')
    stage_src.write_tar(a, tmp_path / 'a.tar'); stage_src.write_tar(b, tmp_path / 'b.tar')
    assert (tmp_path / 'a.tar').read_bytes() == (tmp_path / 'b.tar').read_bytes() and 'scripts/__init__.py' in a
