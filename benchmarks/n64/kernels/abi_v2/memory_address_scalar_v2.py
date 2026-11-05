"""HOST candidate: scalar 32/64-bit Engram address calculation."""

MASK64 = (1 << 64) - 1
MASK32 = (1 << 32) - 1


def mix(value):
    value = (value + 0x9e3779b97f4a7c15) & MASK64
    value = ((value ^ (value >> 30)) * 0xbf58476d1ce4e5b9) & MASK64
    value = ((value ^ (value >> 27)) * 0x94d049bb133111eb) & MASK64
    return value ^ (value >> 31)


def indices(left, tokens, order, head, rows, vocab, seed=0):
    if order not in (2, 3) or rows <= 0 or vocab <= 0:
        raise ValueError('invalid dimensions')
    if any(t < 0 or t >= vocab for t in (*left, *tokens)):
        raise ValueError('invalid token')
    state = mix(((seed << 16) & MASK64) ^ (order << 8) ^ head)
    multipliers = []
    for i in range(order + 1):
        state = mix((state + i) & MASK64)
        multipliers.append((state & MASK32) | 1)
    history = [vocab] * (order - 1) + list(left)
    result = []
    for token in tokens:
        window = (history + [token])[-order:]
        value = 0
        for t, multiplier in zip(window, multipliers):
            value ^= (t * multiplier) & MASK32
        value ^= value >> 15
        value = (value * multipliers[order]) & MASK32
        value ^= value >> 13
        result.append(value % rows)
        history.append(token)
    return result
