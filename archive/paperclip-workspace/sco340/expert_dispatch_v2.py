"""Candidate token-major expert capacity schedule; no expert arithmetic."""

def dispatch(routes, num_experts, capacity):
    if not isinstance(num_experts, int) or num_experts <= 0 or not isinstance(capacity, int) or capacity <= 0:
        raise ValueError('invalid expert count or capacity')
    counts = [0] * num_experts
    width = len(routes[0]) if routes else 0
    result = []
    for token, row in enumerate(routes):
        if len(row) != width:
            raise ValueError('ragged routes')
        for choice, expert in enumerate(row):
            if not isinstance(expert, int) or not 0 <= expert < num_experts:
                raise ValueError('invalid expert')
            position = counts[expert]
            counts[expert] += 1
            result.append((token, choice, expert, position, position < capacity))
    return result
