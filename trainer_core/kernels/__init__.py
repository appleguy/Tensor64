"""Kernel implementations. Each module exposes `register(registry)`.

`reference` in every module is plain, dependency-free PyTorch and is the
fallback. Fast variants declare what they need (device, top_k, torch version)
in `Needs`; the registry only picks them when that holds.
"""
