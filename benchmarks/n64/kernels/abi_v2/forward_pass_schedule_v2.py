"""HOST candidate for the outer routing pass schedule; no model arithmetic."""


def forward_passes(lookahead_mode, previous_passes=1, detach=False):
    if lookahead_mode not in (None, 'prev_token', 'early_layer', 'prev_token_early'):
        raise ValueError('unsupported lookahead mode')
    if not isinstance(previous_passes, int) or isinstance(previous_passes, bool) or previous_passes < 1:
        raise ValueError('previous_passes must be a positive integer')
    if not isinstance(detach, bool):
        raise ValueError('detach must be a boolean')
    # The source attempts to detach a missing previous hidden state in this
    # configuration. Reject it explicitly before publishing a schedule.
    if lookahead_mode == 'prev_token' and previous_passes == 1 and detach:
        raise ValueError('detached previous-token routing requires at least two passes')
    count = previous_passes if lookahead_mode == 'prev_token' else 1
    # Each pass has a fresh routing context; the prior hidden output feeds the
    # next pass after shifting, and pass zero uses the learned default route.
    return tuple((i, None if i == 0 else i - 1, i == count - 1)
                 for i in range(count))
