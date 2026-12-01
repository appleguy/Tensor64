"""CPU negative tests against exact guard statements in generated trainer."""
import ast
import hashlib
import json
from pathlib import Path
import torch

path = Path(r'E:\Tensor64\sco339_eval_20261101\UNCLEAN_j4_train_v1.py')
raw = path.read_bytes()
pin = '91daf640aa770a6baa48fb829df406879bbb0a86f0c042c6da4aae2b09d79262'
if hashlib.sha256(raw).hexdigest() != pin:
    raise ValueError('trainer drift')
tree = ast.parse(raw)
guards = [n for n in ast.walk(tree) if isinstance(n, ast.If) and
          isinstance(n.test, ast.Compare) and ast.unparse(n.test) == 'kd_step_stats is not None' and
          any('UNCLEAN J4: missing or invalid teacher contribution' in ast.unparse(x) for x in n.body)]
if len(guards) != 1:
    raise ValueError('KD guard not unique')
program = compile(ast.fix_missing_locations(ast.Module(body=guards, type_ignores=[])), str(path), 'exec')
def run(stats, lam):
    env = {'torch': torch, 'kd_step_stats': torch.tensor(stats), 'step_kd_lambda': lam, 'step': 0}
    try:
        exec(program, env)
        return 'pass'
    except RuntimeError:
        return 'refused'
cases = {'valid': run([10., 4., 8., 10., 9.], .5),
         'no_targets': run([10., 0., 0., 10., 9.], .5),
         'zero_lambda': run([10., 4., 8., 10., 9.], 0.),
         'nan': run([10., float('nan'), 8., 10., 9.], .5),
         'zero_kd': run([10., 0., 8., 10., 9.], .5)}
if cases != {'valid':'pass','no_targets':'refused','zero_lambda':'refused','nan':'refused','zero_kd':'refused'}:
    raise AssertionError(cases)
if torch.cuda.is_initialized():
    raise AssertionError('CUDA initialized')
out = Path(r'E:\Tensor64\sco339_eval_20261101\UNCLEAN_J4_GUARD_TEST_CPU_V1.json')
with out.open('x', encoding='utf-8') as f:
    json.dump({'label':'UNCLEAN', 'trainer_sha256':pin, 'cases':cases,
               'cuda_initialized':False, 'limits':'isolated guard tests, not a full trainer step'}, f, indent=2)
print(json.dumps({'path':str(out), 'sha256':hashlib.sha256(out.read_bytes()).hexdigest(), 'cases':cases}))
