"""Exported G3 rotary table binding."""
import contextlib
import struct
import numpy as np
import torch


@contextlib.contextmanager
def exported_rope_context(model, export):
    """Temporarily bind the model to the exported G3 rotary tables."""
    if export is None:
        raise ValueError('G3 QAT requires the bound export for its RoPE table')
    blob = (export / 'x5_resident.bin').read_bytes()
    if blob[:8] != b'T64X5R01' or len(blob) < 56:
        raise ValueError('invalid resident asset')
    saved = model.rope.cos_cached, model.rope.sin_cached
    saved_max = model.rope.max_seq_len
    had_forward = 'forward' in model.rope.__dict__
    saved_forward = model.rope.__dict__.get('forward')
    tables = []
    for index in (3, 4):
        off, size = struct.unpack_from('>II', blob, 16 + 8 * index)
        if off < 56 or off + size > len(blob) or size == 0 or size % (32 * 4):
            raise ValueError('invalid resident RoPE table geometry')
        values = np.frombuffer(blob, dtype='>f4', count=size//4, offset=off).astype(np.float32).reshape(-1, 32)
        if not np.isfinite(values).all():
            raise ValueError('nonfinite resident RoPE table')
        tables.append(torch.from_numpy(np.concatenate((values, values), axis=1)))
    if tables[0].shape != tables[1].shape or tables[0].shape[1] != saved[0].shape[1]:
        raise ValueError('model RoPE geometry does not match G3')
    def bounded_rope(seq_len, device):
        if seq_len > tables[0].shape[0]:
            raise ValueError('sequence exceeds exported RoPE table')
        return tables[0][:seq_len].to(device), tables[1][:seq_len].to(device)
    try:
        model.rope.cos_cached, model.rope.sin_cached = tables
        model.rope.max_seq_len = tables[0].shape[0]
        model.rope.forward = bounded_rope
        yield model
    finally:
        model.rope.cos_cached, model.rope.sin_cached = saved
        model.rope.max_seq_len = saved_max
        if had_forward:
            model.rope.forward = saved_forward
        else:
            delattr(model.rope, 'forward')


