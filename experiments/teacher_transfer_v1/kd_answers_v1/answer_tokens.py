"""Fail-closed extraction of answer positions from native llama-server output.

A marker that shares a token with answer text cannot be aligned exactly and is
rejected, rather than silently assigning a teacher distribution to partial text.
"""
import math


class InvalidCompletion(ValueError):
    pass


def extract(response):
    positions = response.get('completion_probabilities', response.get('probs'))
    tokens = response.get('tokens')
    if not isinstance(positions, list) or not isinstance(tokens, list):
        raise InvalidCompletion('token/probability position mismatch')
    pieces = []
    for p in positions:
        if not isinstance(p, dict) or type(p.get('id')) is not int:
            raise InvalidCompletion('invalid sampled token')
        piece = p.get('token')
        if not isinstance(piece, str):
            raise InvalidCompletion('missing token text')
        pieces.append(piece)
    text = ''.join(pieces)
    if text != response.get('content'):
        raise InvalidCompletion('token text does not reconstruct content')
    marker = '</think>'
    if text.count(marker) != 1:
        raise InvalidCompletion('missing or ambiguous end-of-thinking marker')
    split = text.index(marker) + len(marker)
    offset = 0
    first = None
    for i, piece in enumerate(pieces):
        offset += len(piece)
        if offset == split:
            first = i + 1
            break
        if offset > split:
            break
    if first is None:
        raise InvalidCompletion('end-of-thinking marker shares an answer token')
    answer_ids = [p['id'] for p in positions[first:]]
    if not answer_ids or len(tokens) < len(answer_ids) or tokens[-len(answer_ids):] != answer_ids:
        raise InvalidCompletion('answer sampled token id mismatch')
    thinking = text[:split]
    if thinking.startswith('<think>'):
        thinking = thinking[len('<think>'):]
    thinking = thinking[:-len(marker)]
    answer = text[split:]
    if not answer.strip() or '<think>' in answer or '</think>' in answer:
        raise InvalidCompletion('empty or ambiguous answer')
    tops = []
    for p in positions[first:]:
        top = p.get('top_logprobs', p.get('top_probs'))
        if not isinstance(top, list) or len(top) != 32:
            raise InvalidCompletion('expected 32 raw logprobs per answer token')
        ids, logps = [], []
        for item in top:
            idx, prob = item.get('id'), item.get('logprob')
            if type(idx) is not int or idx < 0 or type(prob) not in (int, float) or not math.isfinite(prob) or prob > 0:
                raise InvalidCompletion('invalid raw logprob')
            ids.append(idx)
            logps.append(prob)
        if len(set(ids)) != 32:
            raise InvalidCompletion('duplicate top token')
        tops.append((ids, logps))
    return {'thinking': thinking, 'thinking_tokens': len(tokens) - len(answer_ids),
            'answer': answer, 'answer_token_ids': answer_ids, 'topk': tops}
