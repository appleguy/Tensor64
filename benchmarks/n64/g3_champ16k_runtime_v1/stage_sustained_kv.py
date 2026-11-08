"""Correct the pinned legacy KV writer's 128-position head stride for sustained context."""


def patch(s: str) -> str:
    for old, new, count in (
        ('h * 128 + pos', 'h * E_CTX + pos', 2),
        ('h * (128 * head_dim)', 'h * (E_CTX * head_dim)', 2),
    ):
        if s.count(old) != count:
            raise ValueError('pinned sustained KV writer drift: ' + old)
        s = s.replace(old, new)
    return s
