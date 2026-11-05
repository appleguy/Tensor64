#!/usr/bin/env python3
"""CPU-only post-hoc head truncation. Private inputs/outputs; never opens lockbox text."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
PRIVATE = Path('/Volumes/NVM/Tensor64-Private/working/head_rank_v1')
CORPUS = Path('/Volumes/NVM/Tensor64-Private/working/t64-corpus')
TOKENIZER = CORPUS / 'acquisition_20261013/frozen8k_tokenizer_with_metadata_v1/tokenizer.json'
CHECKPOINT_SHA = '5855afc10d727a616fadc18485b389666ac29bb51ff8e1eb8e622c4c587aff83'
TOKENIZER_SHA = '1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66'
ROOT_SHA = '60ba2d8707c81f033c53284d8566287377cba53af93e396b2ea7401fbbdf35e2'
TRAIN_INDEX_SHA = '796d1fe80cad3d0ba1e796218943cdef5a7f41e11bd3b32e65b96b813f6c23b9'
VAL_INDEX_SHA = '7cd311ad23a09fb6e0e4f7f1c1f7ec73e1d99e97eb8a6067533c82d6836f2fb9'
PROMPTS = Path('/Volumes/NVM/Paperclip/workspaces/tensor64/sco339/UNCLEAN_prompt_rubric_v1.json')
PROMPTS_SHA = '807795bdbbc6542f246095fd231d55bb1cbde98a045b1029e4bbee6879ae9412'
RANKS = (64, 128, 192, 256, 512)
RESIDUALS = [
    'UNCLEAN: legacy contamination findings remain unresolved',
    'DEV is a small original-G1 validation sample, not fresh independent EVAL',
    'SCO-873 source-family and semantic-contamination admission not landed',
    'one trained seed; post-hoc SVD does not predict trained low-rank quality',
    'factor requantization and N64 numerical ABI are outside this experiment',
]


def digest(path: Path) -> str:
    if path.stat().st_size > 64 << 20:
        proc = subprocess.run(['zhash', str(path)], capture_output=True, text=True, check=True)
        value = proc.stdout.split()[0]
        if len(value) != 64:
            raise ValueError('invalid zhash output')
        return value
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pin(path: Path, expected: str, receipt: dict) -> None:
    actual = digest(path)
    if actual != expected:
        raise ValueError(f'input hash mismatch: {path.name}')
    receipt[str(path)] = actual


def save(path: Path, value) -> None:
    with path.open('x', encoding='utf8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def revision() -> str:
    return subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'],
                          capture_output=True, text=True, check=True).stdout.strip()


def contains(sorted_values, value):
    pos = int(np.searchsorted(sorted_values, value))
    return pos < len(sorted_values) and bool(sorted_values[pos] == value)


def prepare(output: Path) -> None:
    from tokenizers import Tokenizer
    started = time.monotonic()
    pins = {}
    root = CORPUS / 'g1_root_20261018'
    views = CORPUS / 'g1_view_capped_20261018'
    pin(TOKENIZER, TOKENIZER_SHA, pins)
    pin(root / 'build_manifest.json', ROOT_SHA, pins)
    manifest = json.loads((root / 'build_manifest.json').read_text())
    # Only membership sidecars are read; no lockbox-role token files are opened.
    names = ['general.bin', 'general.doc_spans.start.npy', 'general.doc_spans.length.npy',
             'general.doc_spans.metadata.npy', 'general.doc_spans.sha256.bin', 'locked_eval_hits.json']
    for name in names:
        record = manifest['files'][name]
        pin(root / name, record if isinstance(record, str) else record['sha256'], pins)
    train_path = views / 'train/train_general.view_doc_ordinals.npy'
    val_path = views / 'val/val_general.view_doc_ordinals.npy'
    pin(train_path, TRAIN_INDEX_SHA, pins)
    pin(val_path, VAL_INDEX_SHA, pins)
    train, val = np.load(train_path, mmap_mode='r'), np.load(val_path, mmap_mode='r')
    for role, index_sha in [('train', TRAIN_INDEX_SHA), ('val', VAL_INDEX_SHA)]:
        path = views / role / f'{role}_general.view_receipt.json'
        receipt = json.loads(path.read_text())
        if (receipt['root_manifest_sha256'] != ROOT_SHA or receipt['split'] != role
                or receipt['index_sha256'] != index_sha):
            raise ValueError('view receipt binding mismatch')
        pins[str(path)] = digest(path)
    if np.intersect1d(train, val).size:
        raise ValueError('train/val ordinal intersection')
    meta = np.load(root / 'general.doc_spans.metadata.npy', mmap_mode='r')
    if np.any(meta['holdout_flag'][train] & 1) or not np.all(meta['holdout_flag'][val] & 1):
        raise ValueError('holdout split flags inconsistent')
    hashes = np.memmap(root / 'general.doc_spans.sha256.bin', mode='r', dtype='V32')
    train_hashes = np.unique(hashes[train])
    train_clusters = np.unique(meta['near_dup_cluster_id'][train])
    locked = json.loads((root / 'locked_eval_hits.json').read_text())
    locked_ordinals, locked_hashes = set(locked['doc_ordinals']), set(locked['doc_sha256'])
    starts = np.load(root / 'general.doc_spans.start.npy', mmap_mode='r')
    lengths = np.load(root / 'general.doc_spans.length.npy', mmap_mode='r')
    tokens = np.memmap(root / 'general.bin', mode='r', dtype='<u2')
    tok = Tokenizer.from_file(str(TOKENIZER))
    rows, seen = [], set()
    for ordinal in np.random.default_rng(41).permutation(val):
        ordinal = int(ordinal)
        length = int(lengths[ordinal])
        sha = bytes(hashes[ordinal]).hex()
        flag = int(meta['holdout_flag'][ordinal])
        cluster = meta['near_dup_cluster_id'][ordinal]
        if (not 33 <= length <= 513 or flag & 6 or ordinal in locked_ordinals
                or sha in locked_hashes or sha in seen or contains(train_hashes, hashes[ordinal])
                or (cluster > 0 and contains(train_clusters, cluster))):
            continue
        start = int(starts[ordinal])
        ids = list(map(int, tokens[start:start + length - 1]))
        if int(tokens[start + length - 1]) != 0 or any(i < 2 or i >= 8192 for i in ids):
            continue
        text = tok.decode(ids, skip_special_tokens=False)
        raw = text.encode('utf8')
        if not 128 <= len(raw) <= 2048:
            continue
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError('source byte hash mismatch')
        if tok.encode(text, add_special_tokens=False).ids != ids:
            continue
        rows.append({'ordinal': ordinal, 'sha256': sha, 'bytes': len(raw), 'ids': ids,
                     'source_id': int(meta['source_id'][ordinal]), 'cluster': int(cluster)})
        seen.add(sha)
        if len(rows) == 64:
            break
    if len(rows) != 64:
        raise ValueError('insufficient eligible DEV documents')
    save(output, {'label': 'UNCLEAN', 'evidence': 'MEASURED-HOST split checks',
                  'source_commit': revision(), 'input_pins': pins, 'documents': rows,
                  'split': 'original G1 val_general, seed41, 64 whole documents',
                  'zero_train_hash_overlap': True, 'zero_train_cluster_overlap': True,
                  'checkpoint_training_binding': 'NOT CHECKED by preparation; evaluation requires original binding',
                  'wall_seconds': time.monotonic() - started, 'residuals': RESIDUALS})
    print(json.dumps({'prepared_documents': 64, 'bytes': sum(r['bytes'] for r in rows),
                      'wall_seconds': time.monotonic() - started}), flush=True)


def windows(ids):
    for start in range(0, len(ids), 256):
        y = ids[start:start + 256]
        yield [0] + y[:-1], y


def bootstrap(nll, byte_counts):
    rng = np.random.default_rng(41)
    picks = rng.integers(0, len(byte_counts), size=(10000, len(byte_counts)))
    scores = nll[:, picks].sum(axis=2) / (math.log(2) * byte_counts[picks].sum(axis=1))
    return {'bpb': (nll.sum(axis=1) / (math.log(2) * byte_counts.sum())).tolist(),
            'bpb_95': np.quantile(scores, [.025, .975], axis=1).T.tolist(),
            'delta_vs_r128_95': np.quantile(scores - scores[2], [.025, .975], axis=1).T.tolist()}


def truncate(weight, rank):
    import torch
    u, s, vh = torch.linalg.svd(weight.double(), full_matrices=False)
    return (u[:, :rank] * s[:rank]).float(), vh[:rank].float()


def evaluate(args) -> None:
    import torch
    from tokenizers import Tokenizer
    from experiments.t64_quality.t64cs_hybrid import build_model
    from experiments.t64_quality.qat_bits_v1 import apply_qat_bits
    started = time.monotonic()
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    pins = {}
    pin(args.checkpoint, CHECKPOINT_SHA, pins)
    pin(TOKENIZER, TOKENIZER_SHA, pins)
    pin(PROMPTS, PROMPTS_SHA, pins)
    dev = json.loads(args.dev.read_text())
    if not dev['zero_train_hash_overlap'] or len(dev['documents']) != 64:
        raise ValueError('invalid DEV receipt')
    for path, sha in dev['input_pins'].items():
        pin(Path(path), sha, pins)
    ck = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)
    # A checkpoint alone may not record corpus membership. Do not silently turn
    # the proposed G1 split into verified held-out data without the original binding.
    training = ck.get('training_data_binding', {})
    binding = json.loads(args.training_binding.read_text()) if args.training_binding else training
    if (binding.get('checkpoint_sha256') != CHECKPOINT_SHA or binding.get('root_manifest_sha256') != ROOT_SHA
            or binding.get('train_index_sha256') != TRAIN_INDEX_SHA):
        raise ValueError('original checkpoint-to-training-root binding evidence required')
    if args.training_binding:
        pins[str(args.training_binding)] = digest(args.training_binding)
    cfg = ck['arch_config']
    if ck['arch'] != 't64cs_hybrid' or cfg['vocab_size'] != 8192 or cfg.get('head_rank') is not None:
        raise ValueError('wrong checkpoint architecture')
    apply_qat_bits(int(ck.get('qat_bits', 4)))
    model = build_model(cfg)
    model.load_state_dict(ck['model_state_dict'], strict=True)
    model.enable_qat(bool(ck.get('qat_enabled', False)))
    model.eval()
    del ck
    args.output.mkdir(parents=True, exist_ok=False)
    names = ['full'] + [f'r{r}' for r in RANKS]
    rows = dev['documents']
    nll = np.zeros((len(names), len(rows)), dtype=np.float64)
    with torch.inference_mode():
        probe = torch.tensor([[0, 23, 49]], dtype=torch.long)
        left = torch.full((1, 2), 8192, dtype=torch.long)
        baseline = model(probe, left_ctx=left)[0]
        features, _, (weight,) = model(probe, left_ctx=left, return_head_features=True)
        torch.testing.assert_close(features @ weight.t(), baseline, rtol=1e-5, atol=1e-5)
        # SVD is computed once, all ranks share exactly the same decomposition.
        u, s, vh = torch.linalg.svd(weight.double(), full_matrices=False)
        factors = [((u[:, :r] * s[:r]).float(), vh[:r].float()) for r in RANKS]
        reconstruction = (features @ factors[-1][1].t()) @ factors[-1][0].t()
        torch.testing.assert_close(reconstruction, baseline, rtol=1e-4, atol=5e-4)
        def logits(h, ix):
            return h @ weight.t() if ix == 0 else (h @ factors[ix-1][1].t()) @ factors[ix-1][0].t()
        for di, row in enumerate(rows):
            for x, y in windows(row['ids']):
                h = model(torch.tensor([x]), left_ctx=left, return_head_features=True)[0][0]
                for ix in range(len(names)):
                    nll[ix, di] += torch.nn.functional.cross_entropy(logits(h, ix), torch.tensor(y), reduction='sum').item()
            print(json.dumps({'scored_document': di + 1}), flush=True)
        summary = bootstrap(nll, np.array([r['bytes'] for r in rows]))
        save(args.output / 'bpb.json', {'label': 'UNCLEAN', 'evidence': 'MEASURED-HOST-CPU',
             'rank_order': names, **summary, 'nll_per_document': nll.tolist(),
             'bytes_per_document': [r['bytes'] for r in rows], 'input_pins': pins,
             'dev_sha256': digest(args.dev), 'source_commit': revision(), 'residuals': RESIDUALS,
             'singular_values': s.tolist(), 'full_rank_max_logit_error': (reconstruction-baseline).abs().max().item()})
        panel = json.loads(PROMPTS.read_text())['prompts']
        if len(panel) != 20:
            raise ValueError('wrong prompt panel')
        tok = Tokenizer.from_file(str(TOKENIZER))
        generations = []
        for ix, name in enumerate(names):
            for pi, prompt in enumerate(panel):
                ids = tok.encode(prompt['text'], add_special_tokens=False).ids
                if not ids or len(ids) + 64 > int(cfg.get('max_seq_len', 512)):
                    raise ValueError('prompt context overflow')
                emitted = []
                generator = torch.Generator(device='cpu').manual_seed(339000 + pi)
                for _ in range(64):
                    h = model(torch.tensor([ids]), left_ctx=left, return_head_features=True)[0][0, -1]
                    distribution = torch.softmax(logits(h, ix).float() / .7, dim=-1)
                    nxt = int(torch.multinomial(distribution, 1, generator=generator))
                    emitted.append(nxt)
                    ids.append(nxt)
                    if nxt == 0:
                        break
                generations.append({'rank': name, 'prompt_id': prompt['id'], 'seed': 339000+pi,
                    'ids': emitted, 'text': tok.decode(emitted, skip_special_tokens=True), 'ended_eos': emitted[-1] == 0})
            print(json.dumps({'generated_rank': name}), flush=True)
        save(args.output / 'generations.json', {'label': 'UNCLEAN', 'evidence': 'MEASURED-HOST-CPU',
             'temperature': .7, 'max_new_tokens': 64, 'top_k': None, 'top_p': None,
             'results': generations, 'input_pins': pins, 'residuals': RESIDUALS})
    save(args.output / 'complete.json', {'source_commit': revision(), 'wall_seconds': time.monotonic()-started,
         'torch': torch.__version__, 'threads': args.threads, 'cuda_initialized': torch.cuda.is_initialized(),
         'outputs': {p.name: digest(p) for p in args.output.iterdir() if p.is_file()}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['prepare', 'evaluate'])
    parser.add_argument('--dev', type=Path, default=PRIVATE / 'DEV.json')
    parser.add_argument('--checkpoint', type=Path, default=PRIVATE / 'inputs/a2-final.pt')
    parser.add_argument('--training-binding', type=Path)
    parser.add_argument('--output', type=Path, default=PRIVATE / 'run1')
    parser.add_argument('--threads', type=int, default=8)
    args = parser.parse_args()
    if args.phase == 'prepare':
        prepare(args.dev)
    else:
        evaluate(args)


if __name__ == '__main__':
    main()
