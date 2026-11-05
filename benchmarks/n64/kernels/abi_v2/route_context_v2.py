"""HOST candidate for lookahead row assembly; values are already normalized."""

def shifted(default, batch_size, sequence_length, prior=None):
    """Assemble independent batch rows, preserving values and their order.

    With no prior state every position uses the learned default. Otherwise
    each row starts with default and receives its own preceding positions.
    Arithmetic, dtypes, cache policy and pass iteration are outside this stage.
    """
    if batch_size <= 0 or sequence_length <= 0 or not default:
        raise ValueError('empty dimensions')
    width = len(default)
    if prior is not None and (len(prior) != batch_size or any(
            len(row) != sequence_length or any(len(v) != width for v in row)
            for row in prior)):
        raise ValueError('prior shape mismatch')
    return [[list(default) if prior is None or j == 0 else list(prior[i][j - 1])
             for j in range(sequence_length)] for i in range(batch_size)]
