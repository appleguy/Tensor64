"""Experimental predecoded embedding lookup, preserving binary32 bit patterns.

This is only the untied-input lookup stage. It does not decode packed weights,
implement the low-rank tied-input path, or define a complete model ABI.
"""


def lookup(table, ids):
    if not table or not table[0] or not ids:
        raise ValueError('empty embedding input')
    width = len(table[0])
    if any(len(row) != width for row in table):
        raise ValueError('ragged embedding table')
    if any(not isinstance(i, int) or isinstance(i, bool) or i < 0 or i >= len(table) for i in ids):
        raise ValueError('invalid token ID')
    if any(not isinstance(v, int) or isinstance(v, bool) or not 0 <= v <= 0xffffffff
           for row in table for v in row):
        raise ValueError('invalid binary32 bits')
    return [list(table[i]) for i in ids]


def input_embedding(state, step, identity):
    """Graph callback; return a fresh state and preserve pre-step embedding e0."""
    if step is not None or identity is not None:
        raise ValueError('invalid input boundary')
    if state.get('head_tied_input', False):
        raise ValueError('low-rank tied input is not implemented')
    values = lookup(state['embedding_bits'], state['input_ids'])
    return {**state, 'hidden_bits': values, 'e0_bits': [row[:] for row in values]}
