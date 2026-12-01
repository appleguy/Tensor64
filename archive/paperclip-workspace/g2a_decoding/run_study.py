#!/usr/bin/env python3
"""Task-local UNCLEAN ML evaluation driver and one completion callback.

Runs on Mac Pro CPU only. No process polling, GPU access, or agent launch loop.
The foreground subprocess wait is the single background waiter for this study.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
OUT = Path('/Volumes/NVM/Tensor64-Private/g2a_decoding')
SOURCE = Path('/Volumes/NVM/AI_Coding_Projects/Tensor64')
SNAPSHOT = HERE / 'model_source'
MODULES = ['model.py', 'moe_lookahead.py', 'qat_scales.py', 'qat_bits_v1.py', 't64cs_hybrid.py', 'engram_v2.py']

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''): h.update(block)
    return h.hexdigest()

def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    os.replace(temp, path)

def api(method, path, body):
    # Keep the bearer value only in curl's stdin config, never command argv/logs.
    base = os.environ['PAPERCLIP_API_URL'].rstrip('/').removesuffix('/api')
    config = '\n'.join([
        'silent', 'show-error', 'fail-with-body',
        'header = '+json.dumps('Authorization: Bearer '+os.environ['PAPERCLIP_API_KEY']),
        'header = '+json.dumps('X-Paperclip-Run-Id: '+os.environ['PAPERCLIP_RUN_ID']),
        'header = "Content-Type: application/json"',
    ])
    data = OUT / 'callback-request.json'
    save(data, body)
    r = subprocess.run(['curl', '--config', '-', '--max-time', '30', '-X', method,
                        '--data-binary', '@'+str(data), base+'/api'+path],
                       input=config, text=True, capture_output=True)
    if r.returncode: raise RuntimeError(f'callback curl exit {r.returncode}: {r.stderr[:300]}')
    parsed = json.loads(r.stdout)
    if not isinstance(parsed, dict): raise ValueError('callback response shape')
    return parsed

def main():
    OUT.mkdir(exist_ok=True)
    lock = (OUT / 'cpu-study.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    started = time.time()
    inputs = json.loads((HERE/'inputs.json').read_text())
    manifest_path = SNAPSHOT / 'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        for rel, expected in manifest.items():
            if sha(SNAPSHOT/rel) != expected: raise ValueError('snapshot source drift')
        for name in MODULES:
            rel = 'experiments/t64_quality/'+name
            if rel not in manifest:
                shutil.copy2(SOURCE/rel, SNAPSHOT/rel)
                manifest[rel] = sha(SNAPSHOT/rel)
        save(manifest_path, manifest)
    else:
        package = SNAPSHOT/'experiments/t64_quality'
        package.mkdir(parents=True, exist_ok=True)
        for name in MODULES:
            shutil.copy2(SOURCE/'experiments/t64_quality'/name, package/name)
        (SNAPSHOT/'experiments/__init__.py').write_text('')
        (package/'__init__.py').write_text('')
        manifest = {str(p.relative_to(SNAPSHOT)): sha(p) for p in SNAPSHOT.rglob('*.py')}
        save(manifest_path, manifest)
    env = dict(os.environ, PYTHONPATH=str(SNAPSHOT), PYTHONUNBUFFERED='1', TOKENIZERS_PARALLELISM='false')
    receipt = {'label':'UNCLEAN', 'state':'generating', 'host':'Mac Pro M2 Ultra', 'device':'cpu',
               'gpu_used':False, 'pid':os.getpid(), 'start_unix':started,
               'input_manifest': inputs, 'model_source': manifest,
               'generator_sha256':sha(HERE/'g2a_generate_v5.py'), 'driver_sha256':sha(Path(__file__)),
               'prior_failure_receipt':str(OUT/'generation-receipt-searchsorted-failure.json'),
               'parent_generator_sha256':'163e62d9aa090dbc26c86597a1e81bd157288db83ddd27d3a01e2d5cfa01c5c5',
               'completed_checkpoints':[]}
    save(OUT/'generation-receipt.json', receipt)
    try:
        for c in inputs['checkpoints']:
            output = OUT / (c['tag']+'-outputs.json')
            if not output.exists():
                args = [sys.executable, str(HERE/'g2a_generate_v5.py'), '--checkpoint', c['checkpoint'],
                        '--checkpoint-sha', c['checkpoint_sha'], '--ckpt-tag', c['tag'],
                        '--tokenizer', c['tokenizer'], '--tokenizer-sha', c['tokenizer_sha'],
                        '--prompts', inputs['prompts'], '--prompts-sha', inputs['prompts_sha'],
                        '--out', str(output), '--device', 'cpu', '--threads', '8']
                with (OUT/(c['tag']+'.stdout.log')).open('a') as stdout, (OUT/(c['tag']+'.stderr.log')).open('a') as stderr:
                    child = subprocess.Popen(args, env=env, stdout=stdout, stderr=stderr)
                    receipt['active_checkpoint'] = c['tag']; receipt['child_pid'] = child.pid
                    save(OUT/'generation-receipt.json', receipt)
                    rc = child.wait()
                if rc: raise RuntimeError(f'{c["tag"]} generator exited {rc}')
            result = json.loads(output.read_text())
            if len(result['results']) != 320 or result['checkpoint_sha256'] != c['checkpoint_sha'] or result['script_sha256'] != receipt['generator_sha256']:
                raise ValueError('checkpoint output binding/count')
            receipt['completed_checkpoints'].append({'tag':c['tag'], 'path':str(output), 'sha256':sha(output)})
            save(OUT/'generation-receipt.json', receipt)
        # Grade only blinded rows. The mapping remains outside the grading panel.
        panel = []
        mapping = []
        for c in inputs['checkpoints']:
            result = json.loads((OUT/(c['tag']+'-outputs.json')).read_text())
            for r in result['results']:
                panel.append({'prompt':r['prompt'], 'text':r['text']})
                mapping.append({'checkpoint':c['tag'], 'arm':r['arm'], 'format':r['format'], 'prompt_id':r['prompt_id']})
        order = list(range(len(panel)))
        random.Random(8681996).shuffle(order)
        blind = []
        key = {}
        for j, i in enumerate(order):
            sample_id = f'b{j+1:03d}'
            blind.append({'id':sample_id, **panel[i]})
            key[sample_id] = mapping[i]
        save(OUT/'blind-panel.json', {'label':'UNCLEAN', 'samples':blind})
        save(OUT/'blind-key.json', key)
        receipt['state'] = 'generation_complete_needs_blind_grades'
    except Exception as exc:
        receipt['state'] = 'failed'
        receipt['error'] = str(exc)
    receipt['wall_seconds'] = time.time()-started
    receipt['end_unix'] = time.time()
    save(OUT/'generation-receipt.json', receipt)
    # Wake this same issue once; no retry loop or status inflation.
    try:
        wake = api('POST', '/agents/'+os.environ['PAPERCLIP_AGENT_ID']+'/heartbeat/invoke', {
            'reason':'SCO-868 CPU generation '+receipt['state']+'; resume blind grading and report from g2a_decoding/CURSOR.md',
            'triggerDetail':'callback', 'payload':{'issueId':os.environ['PAPERCLIP_TASK_ID']},
            'idempotencyKey':'sco868-generation-'+receipt['driver_sha256'][:12]+'-'+receipt['state']})
        save(OUT/'completion-wake.json', {'status':wake.get('status'), 'runId':wake.get('id'), 'state':receipt['state']})
    except Exception as exc:
        save(OUT/'completion-wake.json', {'error':str(exc), 'state':receipt['state']})
    return 0 if receipt['state'].startswith('generation_complete') else 1

if __name__ == '__main__':
    if '--detach' in sys.argv:
        with (OUT/'driver.stdout.log').open('a') as stdout, (OUT/'driver.stderr.log').open('a') as stderr:
            child = subprocess.Popen([sys.executable, str(Path(__file__).resolve())], stdin=subprocess.DEVNULL,
                                     stdout=stdout, stderr=stderr, start_new_session=True)
        save(OUT/'launch.json', {'pid':child.pid, 'script':str(Path(__file__).resolve()), 'device':'cpu'})
        print(json.dumps({'pid':child.pid, 'output':str(OUT)}))
        # One bounded safety wake if the callback fails. No periodic polling.
        import datetime
        now = datetime.datetime.now(datetime.timezone.utc)
        response = api('PATCH', '/issues/'+os.environ['PAPERCLIP_TASK_ID'], {'executionPolicy':{'monitor':{
            'nextCheckAt':(now+datetime.timedelta(hours=3)).isoformat().replace('+00:00','Z'),
            'timeoutAt':(now+datetime.timedelta(hours=8)).isoformat().replace('+00:00','Z'),
            'kind':'external_service', 'serviceName':'sco868-mac-cpu-generation',
            'externalRef':str(OUT/'generation-receipt.json'), 'maxAttempts':1,
            'notes':'One safety wake for detached CPU generation; finish blind grading/report. Completion callback normally wakes first.'
        }}})
        saved = {'status':response.get('status'), 'monitorNextCheckAt':response.get('monitorNextCheckAt'),
                 'assigned':response.get('assigneeAgentId') == os.environ['PAPERCLIP_AGENT_ID'],
                 'assigneeUserId':response.get('assigneeUserId')}
        save(OUT/'monitor-scheduled.json', saved)
        if not saved['monitorNextCheckAt'] or not saved['assigned'] or saved['status'] != 'in_progress':
            raise ValueError('fallback monitor not confirmed')
        print(json.dumps({'monitor_saved':True, 'status':saved['status']}))
        raise SystemExit(0)
    raise SystemExit(main())
