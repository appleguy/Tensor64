"""One committed row per immutable shard; the row file is the commit marker."""
import json
import os
import tempfile
from pathlib import Path

import numpy as np


def _atomic(path, write):
    # Never overwrite a completed file: an interrupted unpublished shard can be
    # reconstructed only if its bytes agree with the pending result.
    fd, name = tempfile.mkstemp(prefix='.pending-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(name, path)
        except FileExistsError:
            if Path(name).read_bytes() != path.read_bytes():
                raise RuntimeError(f'conflicting immutable shard: {path}')
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        os.unlink(name)


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')) + '\n').encode('utf-8')


def committed(root):
    root = Path(root)
    done = {}
    for path in sorted(root.glob('rows-[0-9]*.jsonl')):
        suffix = path.name[5:-6]
        if not suffix.isdigit() or not (root / f'topk-{suffix}.npz').is_file() or not (root / f'thinking-{suffix}.jsonl').is_file():
            raise RuntimeError(f'incomplete committed shard: {path}')
        row = json.loads(path.read_text(encoding='utf-8'))
        if row['candidate_id'] in done:
            raise RuntimeError('duplicate committed candidate')
        done[row['candidate_id']] = row
    return done


def commit(root, index, row, thinking, topk):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    suffix = f'{index:04d}'
    ids = np.asarray([x[0] for x in topk], dtype=np.int32).reshape((-1, 32))
    logprobs = np.asarray([x[1] for x in topk], dtype=np.float16).reshape((-1, 32))
    sampled = np.asarray(row['answer_token_ids'], dtype=np.int32)
    if len(sampled) != len(ids):
        raise ValueError('answer position count mismatch')
    # NPZ byte encoding may differ across runs; if an interrupted file exists,
    # validate contents, rather than changing the already published shard.
    top_path = root / f'topk-{suffix}.npz'
    if top_path.exists():
        with np.load(top_path, allow_pickle=False) as old:
            if not (np.array_equal(old['0_ids'], ids) and np.array_equal(old['0_logprobs'], logprobs) and np.array_equal(old['0_sampled'], sampled)):
                raise RuntimeError('conflicting immutable topk shard')
    else:
        _atomic(top_path, lambda f: np.savez_compressed(f, **{'0_ids': ids, '0_logprobs': logprobs, '0_sampled': sampled}))
    _atomic(root / f'thinking-{suffix}.jsonl', lambda f: f.write(_json_bytes({'candidate_id': row['candidate_id'], 'thinking': thinking})))
    _atomic(root / f'rows-{suffix}.jsonl', lambda f: f.write(_json_bytes(row)))
