"""Constraint definitions and deterministic checkers for the IF corpus.

Classic types use the repository's IFEval-lite checker implementations.
Selected IFBench OOD types are small stdlib implementations of the pinned
upstream verifier semantics; no upstream prompt or response data is imported.
"""
from __future__ import annotations

import random
import re
import string
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

try:
    from .. import ifeval_lite_v1 as ifeval
except ImportError:  # Running this file directly from its package directory.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import ifeval_lite_v1 as ifeval


IFBENCH_COMMIT = "1c40f0c10d9b5c5c2f10a175a28007ebb64f7f4d"
IFBENCH_SOURCE = "https://github.com/allenai/IFBench/tree/" + IFBENCH_COMMIT
IFBENCH_CLASSIC_SOURCE = IFBENCH_SOURCE + "/ifbench/classic_instructions.py"
IFBENCH_OOD_SOURCE = IFBENCH_SOURCE + "/ifbench/instructions.py"

Checker = Callable[[str, dict, str], bool]


def _classic_checker(type_id: str) -> Checker:
    def check(response: str, kwargs: dict, prompt: str) -> bool:
        return bool(ifeval.check_one(type_id, kwargs, prompt, response))

    check.__name__ = "check_" + re.sub(r"\W+", "_", type_id).strip("_")
    return check


def _word_tokens(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)?", text.casefold())


def _sentence_tokens(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text, flags=re.UNICODE)


def _check_word_range(response: str, kwargs: dict, _prompt: str) -> bool:
    count = len(_words(response))
    return kwargs["min_words"] <= count <= kwargs["max_words"]


def _check_unique_words(response: str, kwargs: dict, _prompt: str) -> bool:
    words = response.lower().split()
    unique = {word.strip(string.punctuation + " ") for word in words}
    unique.discard("")
    return len(unique) >= kwargs["N"]


def _check_conjunctions(response: str, kwargs: dict, _prompt: str) -> bool:
    conjunctions = {w.strip(string.punctuation + " ").lower() for w in response.split()}
    conjunctions &= {"and", "but", "for", "nor", "or", "so", "yet"}
    return len(conjunctions) >= kwargs["small_n"]


def _check_numbers(response: str, kwargs: dict, _prompt: str) -> bool:
    clean = response.translate(str.maketrans("", "", string.punctuation))
    return len(re.findall(r"\d+", clean)) == kwargs["N"]


def _check_sentence_keyword(response: str, kwargs: dict, _prompt: str) -> bool:
    sentences = _sentence_tokens(response)
    index = kwargs["N"] - 1
    return index < len(sentences) and bool(
        re.search(r"\b" + re.escape(kwargs["word"]) + r"\b", sentences[index], re.IGNORECASE)
    )


_PRONOUNS = set(
    "i me we us you he him she her it they them my mine our ours your yours his hers its their theirs "
    "myself ourselves yourself yourselves himself herself itself themselves this that these those who whom "
    "whose which what whoever whomever whatever whichever anybody anyone anything everybody everyone everything "
    "nobody nothing somebody someone something each either neither both all some any none".split()
)


def _check_pronouns(response: str, kwargs: dict, _prompt: str) -> bool:
    words = _word_tokens(response.replace("/", " "))
    return sum(word in _PRONOUNS for word in words) >= kwargs["N"]


def _check_word_repeats(response: str, kwargs: dict, _prompt: str) -> bool:
    from collections import Counter

    return max(Counter(_word_tokens(response)).values(), default=0) <= kwargs["small_n"]


def _check_options(response: str, kwargs: dict, _prompt: str) -> bool:
    value = response.strip(string.punctuation + " ").casefold()
    return value in {option.strip(string.punctuation + " ").casefold() for option in kwargs["options"]}


def _check_newline_words(response: str, _kwargs: dict, _prompt: str) -> bool:
    clean = response.translate(str.maketrans("", "", string.punctuation))
    lines = [line for line in clean.strip().split("\n") if line]
    return bool(lines) and len(lines) == len(clean.strip().split())


def _check_title_case(response: str, _kwargs: dict, _prompt: str) -> bool:
    for word in re.findall(r"[A-Za-z]+(?:['’][A-Za-z]+)?", response):
        if not word or not word[0].isalpha():
            continue
        if len(word) == 1:
            if word[0].islower():
                return False
        elif word[0].islower() and (word[1:].islower() or word[1:].isupper()):
            return False
    return True


CHECKERS: dict[str, Checker] = {type_id: _classic_checker(type_id) for type_id in sorted(ifeval.SUPPORTED)}
CHECKERS.update(
    {
        "count:word_count_range": _check_word_range,
        "count:unique_word_count": _check_unique_words,
        "count:conjunctions": _check_conjunctions,
        "count:numbers": _check_numbers,
        "sentence:keyword": _check_sentence_keyword,
        "count:pronouns": _check_pronouns,
        "words:repeats": _check_word_repeats,
        "format:options": _check_options,
        "format:newline": _check_newline_words,
        "format:title_case": _check_title_case,
    }
)


@dataclass(frozen=True)
class ConstraintType:
    type_id: str
    source: str
    family: str
    short_only: bool = False

    def sample(self, rng: random.Random, stem: str) -> tuple[dict, str]:
        return sample_constraint(self.type_id, rng, stem)

    def check(self, response: str, kwargs: dict, prompt: str) -> bool:
        return CHECKERS[self.type_id](response, kwargs, prompt)


IFEVAL_SOURCE = "Tensor64 experiments/t64_quality/ifeval_lite_v1.py"
OOD_SOURCE = "IFBench OOD verifier semantics, adapted at " + IFBENCH_COMMIT

_CLASSIC_FAMILIES = {
    "keywords:existence": "keyword",
    "keywords:frequency": "keyword",
    "keywords:forbidden_words": "keyword",
    "keywords:letter_frequency": "letter",
    "length_constraints:number_words": "length",
    "length_constraints:number_sentences": "sentence_shape",
    "length_constraints:number_paragraphs": "layout",
    "detectable_format:number_bullet_lists": "layout",
    "detectable_format:constrained_response": "short_answer",
    "detectable_format:number_highlighted_sections": "layout",
    "detectable_format:multiple_sections": "layout",
    "detectable_format:title": "layout",
    "combination:two_responses": "layout",
    "combination:repeat_prompt": "repeat",
    "startend:end_checker": "ending",
    "startend:quotation": "layout",
    "change_case:capital_word_frequency": "case",
    "change_case:english_capital": "case",
    "change_case:english_lowercase": "case",
    "punctuation:no_comma": "punctuation",
    "detectable_content:number_placeholders": "placeholder",
    "detectable_content:postscript": "ending",
}

CONSTRAINT_TYPES: dict[str, ConstraintType] = {
    type_id: ConstraintType(type_id, IFEVAL_SOURCE, _CLASSIC_FAMILIES[type_id])
    for type_id in sorted(ifeval.SUPPORTED)
}
CONSTRAINT_TYPES.update(
    {
        type_id: ConstraintType(type_id, OOD_SOURCE, family, short_only=short)
        for type_id, family, short in [
            ("count:word_count_range", "length", False),
            ("count:unique_word_count", "length", False),
            ("count:conjunctions", "lexical", False),
            ("count:numbers", "numeric_token", False),
            ("sentence:keyword", "sentence_shape", False),
            ("count:pronouns", "lexical", False),
            ("words:repeats", "lexical", False),
            ("format:options", "short_answer", True),
            ("format:newline", "layout", True),
            ("format:title_case", "case", False),
        ]
    }
)

WORD_BANK = (
    "willow", "copper", "harbor", "meadow", "lantern", "ribbon", "pebble", "orchard", "window", "marble",
    "feather", "garden", "saffron", "pocket", "cedar", "velvet", "drizzle", "compass", "basket", "teacup",
    "maple", "button", "sunrise", "bridge", "cabin", "paper", "plum", "violin", "cloud", "candle",
)
END_PHRASES = ("a quiet afternoon", "one small bright spot", "a useful first step", "the gentle way forward", "a clear next step")


def sample_constraint(type_id: str, rng: random.Random, stem: str) -> tuple[dict, str]:
    """Return checker kwargs and an independently written English constraint clause."""
    word = lambda: rng.choice(WORD_BANK)
    if type_id == "keywords:existence":
        w = word(); kw = {"keywords": [w]}; clause = f"Use the exact word '{w}' somewhere in your answer."
    elif type_id == "keywords:frequency":
        w = word(); n = rng.choice((1, 2, 3)); relation = rng.choice(("at least", "less than"))
        kw = {"keyword": w, "frequency": n, "relation": relation}
        clause = f"Use '{w}' {f'at least {n}' if relation == 'at least' else f'fewer than {n}'} times."
    elif type_id == "keywords:forbidden_words":
        w = word(); kw = {"forbidden_words": [w]}; clause = f"Avoid the exact word '{w}'."
    elif type_id == "keywords:letter_frequency":
        letter = rng.choice("aeiourstln"); n = rng.choice((8, 12, 16, 20)); relation = rng.choice(("at least", "less than"))
        kw = {"letter": letter, "let_frequency": n, "let_relation": relation}
        clause = f"Use the letter '{letter}' {f'at least {n}' if relation == 'at least' else f'fewer than {n}'} times."
    elif type_id == "length_constraints:number_words":
        relation = rng.choice(("at least", "less than")); n = rng.choice((16, 24, 32, 44, 56, 68, 80) if relation == "at least" else (30, 40, 52, 64, 80))
        kw = {"num_words": n, "relation": "greater than or equal to" if relation == "at least" else "less than"}
        clause = f"Write {f'at least {n}' if relation == 'at least' else f'fewer than {n}'} words."
    elif type_id == "length_constraints:number_sentences":
        relation = rng.choice(("at least", "less than")); n = rng.choice((2, 3, 4, 5, 6))
        kw = {"num_sentences": n, "relation": "greater than or equal to" if relation == "at least" else "less than"}
        clause = f"Use {f'at least {n}' if relation == 'at least' else f'fewer than {n}'} sentences."
    elif type_id == "length_constraints:number_paragraphs":
        n = rng.choice((2, 3)); kw = {"num_paragraphs": n}
        clause = f"Write exactly {n} paragraphs and separate them with a line containing three asterisks (***)."
    elif type_id == "detectable_format:number_bullet_lists":
        n = rng.choice((2, 3, 4)); kw = {"num_bullets": n}
        clause = f"Give exactly {n} bullet lines, each beginning with a hyphen."
    elif type_id == "detectable_format:constrained_response":
        sentence = rng.choice(("My answer is yes.", "My answer is no.", "My answer is maybe."))
        kw = {}; clause = f"Include this exact sentence in your reply: {sentence}"
    elif type_id == "detectable_format:number_highlighted_sections":
        n = rng.choice((1, 2, 3)); kw = {"num_highlights": n}
        clause = f"Highlight at least {n} short phrases by putting each phrase between single asterisks."
    elif type_id == "detectable_format:multiple_sections":
        n = rng.choice((2, 3)); splitter = rng.choice(("Part", "Topic", "Area")); kw = {"num_sections": n, "section_spliter": splitter}
        clause = f"Use at least {n} sections, each with a heading in the form '{splitter} 1'."
    elif type_id == "detectable_format:title":
        kw = {}; clause = "Start with a short title enclosed by double angle brackets, like <<A Small Garden>>."
    elif type_id == "combination:two_responses":
        kw = {}; clause = "Give two different brief answers separated by a line containing exactly six asterisks (******)."
    elif type_id == "combination:repeat_prompt":
        repeated = stem.strip().split(".", 1)[0].strip()
        if len(repeated.split()) > 12:
            repeated = " ".join(repeated.split()[:12])
        kw = {"prompt_to_repeat": repeated}; clause = f"Begin by repeating this exact line: {repeated}"
    elif type_id == "startend:end_checker":
        phrase = rng.choice(END_PHRASES); kw = {"end_phrase": phrase}
        clause = f"Finish with the exact phrase '{phrase}'."
    elif type_id == "startend:quotation":
        kw = {}; clause = "Put the entire answer inside one pair of double quotation marks."
    elif type_id == "change_case:capital_word_frequency":
        n = rng.choice((1, 2)); kw = {"capital_relation": "greater than or equal to", "capital_frequency": n}
        clause = f"Include at least {n} word{'s' if n != 1 else ''} written entirely in capital letters."
    elif type_id == "change_case:english_capital":
        kw = {}; clause = "Write the entire answer using capital letters."
    elif type_id == "change_case:english_lowercase":
        kw = {}; clause = "Write the entire answer using lowercase letters."
    elif type_id == "punctuation:no_comma":
        kw = {}; clause = "Do not use any commas."
    elif type_id == "detectable_content:number_placeholders":
        n = rng.choice((1, 2, 3)); kw = {"num_placeholders": n}
        clause = f"Include at least {n} short placeholders enclosed in square brackets, such as [item]."
    elif type_id == "detectable_content:postscript":
        marker = rng.choice(("P.S.", "P.P.S")); kw = {"postscript_marker": marker}
        clause = f"Add a short postscript that begins with {marker}."
    elif type_id == "count:word_count_range":
        low = rng.choice((12, 16, 20, 24)); high = low + rng.choice((8, 12, 16)); kw = {"min_words": low, "max_words": high}
        clause = f"Keep the answer between {low} and {high} words."
    elif type_id == "count:unique_word_count":
        n = rng.choice((10, 12, 15, 18, 22)); kw = {"N": n}
        clause = f"Use at least {n} different words."
    elif type_id == "count:conjunctions":
        n = rng.choice((2, 3)); kw = {"small_n": n}
        clause = f"Use at least {n} different coordinating words, such as and, but, or yet."
    elif type_id == "count:numbers":
        n = rng.choice((0, 1, 2)); kw = {"N": n}
        clause = f"Include exactly {n} numeral{'s' if n != 1 else ''}."
    elif type_id == "sentence:keyword":
        n = rng.choice((1, 2, 3)); w = word(); kw = {"N": n, "word": w}
        clause = f"Include the word '{w}' in sentence {n}."
    elif type_id == "count:pronouns":
        n = rng.choice((2, 3, 4)); kw = {"N": n}
        clause = f"Use at least {n} English pronouns."
    elif type_id == "words:repeats":
        n = rng.choice((2, 3, 4)); kw = {"small_n": n}
        clause = f"Do not use any single word more than {n} times."
    elif type_id == "format:options":
        options = ["yes", "no", "maybe"]; kw = {"options": options}
        clause = "Answer with exactly one of these options and nothing else: yes, no, or maybe."
    elif type_id == "format:newline":
        kw = {}; clause = "Write each word on its own line."
    elif type_id == "format:title_case":
        kw = {}; clause = "Write the answer in title case, capitalizing the first letter of each word."
    else:
        raise KeyError(f"No constraint sampler for {type_id}")
    return kw, clause


def compatible(type_ids: list[str]) -> bool:
    families = [CONSTRAINT_TYPES[type_id].family for type_id in type_ids]
    if len(families) != len(set(families)):
        return False
    if "short_answer" in families and len(families) > 1:
        return False
    if "keywords:frequency" in type_ids and "words:repeats" in type_ids:
        return False
    return True


def sample_constraints(rng: random.Random, stem: str, count: int) -> list[dict]:
    candidates = list(CONSTRAINT_TYPES)
    for _ in range(100):
        picked = rng.sample(candidates, count)
        if compatible(picked):
            constraints = []
            for type_id in picked:
                kwargs, clause = CONSTRAINT_TYPES[type_id].sample(rng, stem)
                constraints.append({"type": type_id, "source": CONSTRAINT_TYPES[type_id].source, "kwargs": kwargs, "instruction": clause})
            return constraints
    raise RuntimeError(f"Could not sample {count} compatible constraint types")


def check_constraint(prompt: str, response: str, constraint: dict) -> bool:
    return CONSTRAINT_TYPES[constraint["type"]].check(response, constraint["kwargs"], prompt)


def score_constraints(prompt: str, response: str, constraints: list[dict]) -> list[bool]:
    return [check_constraint(prompt, response, item) for item in constraints]
