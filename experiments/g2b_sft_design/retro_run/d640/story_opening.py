"""Deterministic short-opening framing for the frozen D640 story arm."""
import re

from experiments.g2b_sft_design.templates import text_ids
from experiments.g2b_sft_design.retro_run.d640.audit_story_instruction_supply import MIN_OPENING

_SENTENCE = re.compile(r'[.!?][\"\'”’)]*(?=\s|$)')
_WORD = re.compile(r'\S+(?=\s|$)')


def split_opening(tokenizer, text, minimum=MIN_OPENING, cap=48):
    """First eligible sentence, else last sentence/word within cap; preserve text exactly."""
    if not isinstance(text, str) or not text or minimum < 1 or cap < minimum:
        raise ValueError('invalid story or opening limits')
    sentences = []
    for match in _SENTENCE.finditer(text):
        end = match.end()
        count = len(text_ids(tokenizer, text[:end]))
        if count > cap:
            break
        sentences.append((end, count))
        if count >= minimum and end < len(text):
            return text[:end], text[end:]
    eligible = [end for end, count in sentences if count >= minimum and end < len(text)]
    if eligible:
        end = eligible[-1]
        return text[:end], text[end:]
    words = []
    for match in _WORD.finditer(text):
        end = match.end()
        count = len(text_ids(tokenizer, text[:end]))
        if count > cap:
            break
        if count >= minimum and end < len(text):
            words.append(end)
    if not words:
        raise ValueError('no word boundary within opening limits with remaining text')
    end = words[-1]
    return text[:end], text[end:]
