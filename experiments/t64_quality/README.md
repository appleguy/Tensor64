# T64 quality and training

The training runner is intentionally Python because the model, autograd, optimizer, tokenizer, and resumable-checkpoint path are already implemented on PyTorch/NumPy. Keeping architecture parsing and KD loss scheduling in `train_t64cs.py` lets CPU fixtures exercise the same code that a future admitted run would call, without introducing a second implementation. This is a narrow exception for the existing training stack; new fleet utilities and large-data scanners should follow the repository's Go default.

Trainer changes and CPU-only verification do not imply that a dataset, cache, or GPU run is authorized. Follow the current freeze packet and WRX admission requirements before execution.
