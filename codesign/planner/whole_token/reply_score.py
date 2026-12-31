"""Aggregate a replayed prompt and sampled later tokens at explicit reply lengths."""
from math import isfinite
from statistics import mean


def reply_score(prompts, later_tokens, lengths):
    """Return milliseconds per reply, keeping the sampled routes visible.

    Each prompt and later token is an (elapsed, CPU) pair. Later durations
    are sampled independently from the prompts when matching routes are
    unavailable. Length includes the first token. The first token also
    supports a zero-later-token reply.
    """
    prompts = tuple(prompts)
    later_tokens = tuple(later_tokens)
    lengths = tuple(lengths)
    if not prompts or not lengths or any(type(n) is not int or n <= 0 for n in lengths):
        raise ValueError("need prompts and positive integral reply lengths")
    if any(n > 1 for n in lengths) and not later_tokens:
        raise ValueError("later tokens are required for these lengths")
    for elapsed, cpu in (*prompts, *later_tokens):
        if not isfinite(elapsed) or not isfinite(cpu) or min(elapsed, cpu) < 0:
            raise ValueError("invalid elapsed or CPU sample")
    first, first_cpu = map(mean, zip(*prompts))
    later, later_cpu = map(mean, zip(*later_tokens)) if later_tokens else (0., 0.)
    return {
        n: dict(first_ms=first, later_token_ms=later, later_ms=(n-1)*later,
                cpu_first_ms=first_cpu, cpu_later_ms=(n-1)*later_cpu,
                total_ms=first+(n-1)*later, samples=(len(prompts),len(later_tokens)))
        for n in lengths
    }


def search_reply(seed, neighbors, prompt_replay, token_replay, prompts, later_tokens,
                 lengths, *, passes=1):
    """Rank checked layouts on shared, preloaded prompt and later-token fit samples."""
    from placement_search import search

    cohort = tuple(prompts), tuple(later_tokens)
    lengths = tuple(lengths)

    def replay(layout, cases):
        prompt_cases, token_cases = cases
        first = tuple(prompt_replay(layout, case) for case in prompt_cases)
        later = tuple(token_replay(layout, case) for case in token_cases)
        if any(row is None for row in (*first, *later)):
            return None
        horizons = reply_score(first, later, lengths).values()
        return (
            mean(row["total_ms"] for row in horizons),
            mean(row["cpu_first_ms"] + row["cpu_later_ms"] for row in horizons),
        )

    return search(seed, neighbors, replay, (cohort,), passes=passes)
