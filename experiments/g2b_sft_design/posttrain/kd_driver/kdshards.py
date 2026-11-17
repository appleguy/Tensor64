"""Sharded resumable LFM3 d1 top-32 scoring on W680 3070. Round-robins sources; skips exact-dup drops.
usage: kdshards.py [--max-shards N] [--docs-per-shard 5000] [--dry-run [SRC]]
--dry-run: 20 docs of one source, name dry_<src>, output under tmp/t64kd/dry, no rates.tsv, W680 files deleted,
any step failure -> nonzero exit, then validates the .bin with kd_bin.read_bin."""
import argparse, json, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pyarrow.parquet as pq

CM = Path('/Volumes/Vault/Tensor64/corpus-build-20261117/current_mix')
OUT = Path('/Volumes/Vault/Tensor64/kd_lfm3_d1')
TMP = Path('/Volumes/NVM/AI_Agent_Runtime/tmp/t64kd')
SRC = ['fineweb', 'dclm', 'cosmopedia', 'p2', 'retro']
STRIDE = 7  # take every 7th kept doc so shards sample the whole file
LOG = OUT / 'rates.tsv'

ap = argparse.ArgumentParser()
ap.add_argument('--max-shards', type=int, default=1000)
ap.add_argument('--docs-per-shard', type=int, default=5000)
ap.add_argument('--dry-run', nargs='?', const='fineweb', choices=SRC, metavar='SRC')
a = ap.parse_args()
DRY = a.dry_run
if DRY:
    OUT = TMP / 'dry'; OUT.mkdir(exist_ok=True); SRC = [DRY]; a.max_shards = 1; a.docs_per_shard = 20
drops = set((TMP / 'drops16.txt').read_text().split())
print('drops', len(drops), flush=True)
gens = {}


def docs(src):
    f = pq.ParquetFile(CM / f'candidate.{src}.parquet')
    k = 0
    for rg in range(f.num_row_groups):
        t = f.read_row_group(rg, columns=['doc_id', 'text']).to_pydict()
        for d, x in zip(t['doc_id'], t['text']):
            if d[:16] in drops or not x or len(x) < 300:
                continue
            k += 1
            if k % STRIDE == 0:
                yield d, x[:6000]


def validate(path, rows):
    import numpy as np
    from kd_bin import read_bin
    b = read_bin(path)
    assert set(b) == {r['id'] for r in rows}, 'doc id set mismatch'
    for i, (ids, ti, lp) in b.items():
        assert len(ids) > 0 and ti.shape == (len(ids), 32) and lp.shape == ti.shape, f'shape {i}'
        assert np.isfinite(lp.astype(np.float32)).all(), f'non-finite lp {i}'
    print('DRY OK', path, len(b), 'docs', sum(len(v[0]) for v in b.values()), 'tokens', flush=True)


for s in SRC:
    gens[s] = docs(s)
n = 0
cursor = {s: 0 for s in SRC}
while n < a.max_shards:
    for s in SRC:
        if n >= a.max_shards:
            break
        i = cursor[s]; cursor[s] += 1
        name = f'dry_{s}' if DRY else f'{s}_{i:04d}'
        rows = []
        for d, x in gens[s]:
            rows.append({'id': d, 'text': x})
            if len(rows) >= a.docs_per_shard:
                break
        if not rows:
            continue
        outp = OUT / f'{name}.top32.bin'
        n += 1
        if DRY:
            outp.unlink(missing_ok=True)
        if outp.exists() or (OUT / f'{name}.top32.jsonl').exists():
            print('skip', name, flush=True); continue
        inp = TMP / f'{name}.jsonl'
        inp.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        subprocess.run(['scp', '-q', str(inp), f'w680:C:/w680/t64score/{name}.jsonl'], check=True)
        L = r'D:\w680\llama-native-build\bin\llama.dll'; M = r'C:\w680\models\LFM3-1.7B-Q5_K_M.gguf'
        rc = (rf'cd /d C:\w680\t64score&& C:\w680\t64\Scripts\python.exe C:\w680\t64score\llama_prefill_topk.py --lib {L} --model {M} '
              rf'--docs {name}.jsonl --out {name}.top32.bin --format bin --topk 32 --max-len 2048 --n-batch 4096 --n-ubatch 4096 '
              rf'--topk-device cpu --threads 8 --cuda-visible-physical 1')
        t0 = time.time()
        cmd = ['supervisor', 'lease', 'run', '-purpose', f'kd shard {name}', '-ttl', '20m' if DRY else '90m', '-wait', '30m',
               'w680/gpu/1', 't64-tok-sonnet', '--', 'ssh', '-o', 'BatchMode=yes', 'w680', rc]
        r = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        line = next((l for l in r.stdout.splitlines() if l.startswith('{"model"')), None)
        if r.returncode or not line:
            print('FAIL', name, r.returncode, (r.stdout + r.stderr)[-400:], flush=True)
            if DRY:
                sys.exit(1)
            continue
        m = json.loads(line)
        tmpo = OUT / f'{name}.top32.bin.part'
        subprocess.run(['scp', '-q', f'w680:C:/w680/t64score/{name}.top32.bin', str(tmpo)], check=True)
        tmpo.rename(outp)
        subprocess.run(['ssh', '-o', 'BatchMode=yes', 'w680', rf'del C:\w680\t64score\{name}.jsonl C:\w680\t64score\{name}.top32.bin'], capture_output=True, check=DRY)
        inp.unlink()
        if DRY:
            validate(outp, rows); continue
        with LOG.open('a') as fh:
            fh.write(f"{name}\t{m['docs']}\t{m['tokens']}\t{m['sec']}\t{m['tok_per_s']}\t{m['hours_per_1b_tokens']}\n")
        print('done', name, m['tokens'], m['tok_per_s'], flush=True)
