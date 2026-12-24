"""Stock Lightning DDP process management with the sealed trainer's own gradient reduction.

DDPStrategy starts NCCL and ranks. The Tensor64 update (distributed.ranked_step with make_reducer, sparse Engram
all-gather, global clipping) reduces gradients itself, so the module is NOT wrapped in a second DistributedDataParallel.
Not wrapping also keeps the module state_dict identical to world 1: checkpoints are interchangeable between world sizes.
"""
from lightning.pytorch.strategies import DDPStrategy


class SealedReducerDDP(DDPStrategy):
    def _setup_model(self, model):
        return model

    def _register_ddp_hooks(self):
        return None
