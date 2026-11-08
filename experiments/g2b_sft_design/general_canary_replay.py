"""General-only bounded canary sampler; never an admitted production replay."""
import numpy as np
import torch
from experiments.g2b_sft_design.p2_general_replay import P2GeneralReplay
from experiments.g2b_sft_design.p2_admitted_dev import P2AdmittedDev
from experiments.g2b_sft_design.production_p2_binding import P2_RECEIPT, TOKENIZER


class GeneralCanaryReplay:
    def __init__(self, store, root, tokenizer, seq_len, seed, left_len, binding):
        self.p2 = P2GeneralReplay(store, seq_len, binding, seed=seed, left_len=left_len)
        self.dev = P2AdmittedDev(root, P2_RECEIPT, TOKENIZER, tokenizer, seq_len, left_len)
        self.val = self.dev.val

    def batch(self, batch_size, device):
        rows = [self.p2.draw() for _ in range(batch_size)]
        return tuple(torch.as_tensor(np.stack([r[name] for r in rows]), device=device, dtype=torch.long)
                     for name in ('x', 'y', 'left'))

    def val_batches(self, *args):
        return self.dev.val_batches(*args)

    def state(self):
        state = self.p2.state()
        state['pool']['exposures'] = state['pool']['exposures'].tobytes()
        state['pool']['active'] = state['pool']['active'].astype('<u4', copy=False).tobytes()
        return {'schema': 't64-g2b-general-canary-v1', 'p2': state}

    def set_state(self, state):
        if state.get('schema') != 't64-g2b-general-canary-v1':
            raise ValueError('not a general-only canary checkpoint')
        p2 = dict(state['p2']); p2['pool'] = dict(p2['pool'])
        p2['pool']['exposures'] = np.frombuffer(p2['pool']['exposures'], dtype=np.uint8).copy()
        p2['pool']['active'] = np.frombuffer(p2['pool']['active'], dtype='<u4').astype(np.uint32, copy=True)
        self.p2.set_state(p2)
