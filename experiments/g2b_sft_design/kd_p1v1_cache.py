"""Launch the LFM cache with the pinned torch environment and existing HF dependencies, or freeze complete chunks."""
import json
import runpy
import sys
from pathlib import Path

ROOT = Path(r'E:\Tensor64\kd-p1v1-20261109')
TEACHER_SITE = r'E:\z-build\venv-teacher-bakeoff\Lib\site-packages'


def writer():
    # Keep torch from the selected torch-upgrade venv, but pre-load compatible
    # numpy before torch; the existing LFM transformers env supplies HF deps.
    sys.path.insert(0, TEACHER_SITE)
    import numpy  # noqa: F401
    sys.path.remove(TEACHER_SITE)
    import torch
    if not torch.__version__.startswith('2.14.'):
        raise RuntimeError('requires the torch-upgrade 2.14 environment')
    sys.path.insert(0, TEACHER_SITE)
    import transformers
    if transformers.__version__ != '5.20.2':
        raise RuntimeError('unexpected teacher transformers version')
    script = Path('experiments/teacher_transfer_v1/t64_cache_hf.py').resolve()
    sys.path.insert(0, str(script.parent))
    sys.argv = [str(script), '--packet', str(ROOT / 'packet'), '--projection', str(ROOT / 'projection/lfm25-p1v1.P1_projection.npy'),
                '--model-dir', r'E:\Tensor64\sco139\models\LFM2.5-8B-A1B-Base', '--chunk-dir', str(ROOT / 'chunks'),
                '--label', 'lfm25-8b-a1b-base-p1v1-bf16', '--device', 'cuda', '--dtype', 'bf16']
    runpy.run_path(str(script), run_name='__main__')


def freeze():
    from experiments.t64_quality.kd_shards_v1 import main as freeze_main
    plan = json.loads((ROOT / 'packet/PLAN.json').read_text())
    spec = json.loads((ROOT / 'packet/SPEC_CANDIDATE_NOT_ADMITTED.json').read_text())
    record = json.loads((ROOT / 'record/record_meta.json').read_text())
    chunks, end = [], 0
    for c in plan['chunks']:
        if c['micro_lo'] != end:
            raise ValueError('packet chunks are not contiguous')
        end = c['micro_hi']
        path = ROOT / 'chunks' / f"chunk-{c['chunk']:03d}.meta.json"
        meta = json.loads(path.read_text())
        if (meta['request_sha256'] != c['request_sha256'] or meta['micro_lo'] != c['micro_lo']
                or meta['micro_hi'] != end or meta['top_k'] != 32):
            raise ValueError('chunk does not match packet')
        chunks.append(path)
    if end != record['n_micro'] or not chunks:
        raise ValueError('incomplete cache horizon')
    meta = json.loads(chunks[0].read_text())
    pins = json.loads(Path(r'E:\Tensor64\sco139\pins\LFM2.5-8B-A1B-Base.pins.json').read_text())
    weights = [x for x in pins['files'] if x['file'] == 'model.safetensors']
    if len(weights) != 1:
        raise ValueError('teacher weight pin missing')
    pmeta = json.loads((ROOT / 'projection/lfm25-p1v1.P1_meta.json').read_text())
    teacher = dict(weights_sha256=weights[0]['sha256'], tokenizer_sha256=pmeta['teacher_tokenizer_sha256'],
                   student_tokenizer_sha256=pmeta['student_tokenizer_sha256'], projection_sha256=spec['projection_sha256'],
                   projection_policy=spec['projection_policy'], engine=meta['engine'])
    residuals = ['UNCLEAN host cache; P1 first-piece projection is approximate.',
                 'Unaligned and excluded teacher rows are not KD targets; projected probability is conditional.',
                 'Teacher execution and model quality are not validated by shard freezing.']
    def write_once(path, value):
        if path.exists():
            if json.loads(path.read_text()) != value:
                raise ValueError(f'existing {path} differs')
        else:
            with path.open('x') as f:
                json.dump(value, f, indent=2)
    tp, rp = ROOT / 'teacher.json', ROOT / 'residuals.json'
    write_once(tp, teacher); write_once(rp, residuals)
    sys.argv = ['kd_shards_v1', '--record', str(ROOT / 'record'), '--chunks', *map(str, chunks), '--teacher', str(tp),
                '--residuals', str(rp), '--student-vocab', str(spec['student_vocab']), '--out', str(ROOT / 'cache.json')]
    freeze_main()


if __name__ == '__main__':
    if len(sys.argv) != 2 or sys.argv[1] not in ('writer', 'freeze'):
        raise SystemExit('usage: kd_p1v1_cache.py writer|freeze')
    (writer if sys.argv[1] == 'writer' else freeze)()
