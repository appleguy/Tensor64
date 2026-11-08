"""Pack the checkpoint extractor's FP32 router tensors as big-endian floats."""
from pathlib import Path
import hashlib
import json
import numpy as np

def pack(directory, layers=10, dim=512, experts=10):
    directory=Path(directory)
    meta=json.loads((directory/'manifest.json').read_text())
    entries={v['name']:v for v in meta['tensors']}
    names=['lookahead.default_h','lookahead.early_norm.weight'] + [f'routers.{i}.weight' for i in range(layers)]
    shapes=[(dim,), (dim,)] + [(experts,dim)]*layers
    out=[]
    for name, shape in zip(names,shapes):
        e=entries[name]
        if e['kind']!='native_tensor' or len(e['files'])!=1 or tuple(e['shape'])!=shape:
            raise ValueError(f'{name}: incompatible tensor')
        f=e['files'][0]; path=directory/f['path']
        if path.parent != directory or path.stat().st_size!=f['bytes'] or hashlib.sha256(path.read_bytes()).hexdigest()!=f['sha256']:
            raise ValueError(f'{name}: hash, size or path mismatch')
        a=np.load(path,allow_pickle=False)
        if a.dtype!=np.float32 or a.shape!=shape or not np.isfinite(a).all():
            raise ValueError(f'{name}: expected finite FP32 tensor')
        out.append(a.astype('>f4').tobytes())
    return b''.join(out)
