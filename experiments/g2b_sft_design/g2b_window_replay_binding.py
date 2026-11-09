"""Hash-bound, unadmitted G2-B replay input and validation data."""
import argparse
import hashlib
import json
from pathlib import Path

FILES = ('x.npy', 'y.npy', 'left.npy', 'y_len.npy', 'sha.npy', 'record_meta.json', 'val.npz')
MANIFEST = 'g2b_replay_manifest.json'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def create(root, tokenizer, arch):
    root = Path(root)
    data = {'schema': 't64-g2b-window-replay-v1', 'role': 'UNCLEAN-diagnostic',
            'files': {name: sha(root / name) for name in FILES},
            'tokenizer_sha256': sha(tokenizer), 'architecture_sha256': sha(arch)}
    path = root / MANIFEST
    with path.open('x', encoding='utf-8') as f:
        json.dump(data, f, sort_keys=True, indent=1)
        f.write('\n')
    return sha(path)


def verify(root, expected, tokenizer, arch, *, batch_size, seq_len, grad_accum):
    if not isinstance(expected, str) or len(expected) != 64 or any(c not in '0123456789abcdef' for c in expected):
        raise ValueError('G2-B replay manifest SHA256 required (lowercase hex)')
    if root is None or arch is None:
        raise ValueError('G2-B replay requires --window-replay and --arch-file')
    root = Path(root)
    path = root / MANIFEST
    if sha(path) != expected:
        raise ValueError('G2-B replay manifest SHA256 mismatch')
    data = json.loads(path.read_text(encoding='utf-8'))
    if (data.get('schema') != 't64-g2b-window-replay-v1' or data.get('role') != 'UNCLEAN-diagnostic'
            or set(data.get('files', {})) != set(FILES)):
        raise ValueError('invalid G2-B replay manifest')
    if sha(tokenizer) != data.get('tokenizer_sha256') or sha(arch) != data.get('architecture_sha256'):
        raise ValueError('G2-B replay tokenizer or architecture mismatch')
    for name in FILES:
        if sha(root / name) != data['files'][name]:
            raise ValueError(f'G2-B replay file hash mismatch: {name}')
    rec = json.loads((root / 'record_meta.json').read_text(encoding='utf-8'))
    if (rec['B'], rec['S'], rec['grad_accum']) != (batch_size, seq_len, grad_accum):
        raise ValueError('G2-B replay geometry mismatch')
    return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--record', type=Path, required=True)
    p.add_argument('--tokenizer', type=Path, required=True)
    p.add_argument('--arch', type=Path, required=True)
    a = p.parse_args()
    print(create(a.record, a.tokenizer, a.arch))


if __name__ == '__main__':
    main()
