#!/usr/bin/env python3
"""Whole-document no-math / no-code / no-non-English screen for the pretraining text sources.

Owner policy (2026-10-15): newly admitted training data must exclude code, mathematics and non-English.
This module is the DOCUMENT-level feature extractor + rule set used to build the `refined_v3` sampler view
(`build_refined_v3_policy_view_v1.py`).  It is a conservative heuristic (favours false rejection) and is NOT
a proof of absence; `audit_refined_v3_independent_v1.py` is the separate-method check.

Reuses the regex vocabulary of the 2026-10-14 corpus audit (audit.py: latex / html / code regexes and the
English / foreign stop-word sets) so the view and the audit agree on definitions.
Pure stdlib (no numpy / tokenizers) so it can run under multiprocessing.
"""
from __future__ import annotations

import re

RULE_VERSION = "policy-screen-pretrain-v1"

R_LATEX = re.compile(r"\\[a-zA-Z]{2,}")
R_DOLLAR_MATH = re.compile(r"\$[^$\n]{1,120}[\\^_=+][^$\n]{0,120}\$")
R_PAREN_MATH = re.compile(r"\\\(|\\\[|\\begin\{")
R_MATHSYM = re.compile("[∑∫√∞≤≥≠≈±×÷∂∇πθΔ∈∀∃⊂∩∪⇒]")
R_ARITH = re.compile(r"\d[\d,.]*\s*[+×÷*=^−]\s*\(?\d|\d\s+[-/]\s+\d+\s*=")
R_ALGEQ = re.compile(r"(?<![\w.])[a-zA-Z]\s*=\s*[-+(]?\s*[\da-zA-Z(]")
R_FUNC = re.compile(r"\b[fgh]\s*\(\s*[a-z0-9]\s*\)\s*=")
R_CODE = re.compile(r"\bdef \w+\(|\bimport \w+|#include|\bfunction\s*\(|\breturn\b.*;|\bvar \w+ ?=|=>|\bpublic (?:static|class)|\bSELECT .* FROM\b|\bprintf?\(|\bconsole\.log|System\.out|</?\w+>", re.I | re.M)
R_HTML = re.compile(r"</?[a-zA-Z][a-zA-Z0-9]*(?:\s[^<>]{0,80})?/?>")
R_BRACE = re.compile(r"[{}]")
R_CODEKW = re.compile(r"\b(?:javascript|python|java|c\+\+|php|sql|html|css|json|xml|api|algorithm|compiler|debug|syntax|variable|array|boolean|integer|string|loop|function|source code|software developer|programming)\b", re.I)
R_FENCE = re.compile(r"```|~~~|^\s{4,}\S.*[;{}]\s*$", re.M)

# Broad lexicon: needs a high rate AND >= 12 hits.
MATH_WORDS = re.compile(
    r"\b(?:equations?|theorems?|lemmas?|corollar(?:y|ies)|polynomials?|integrals?|derivatives?|algebra(?:ic)?|calculus|"
    r"trigonometr(?:y|ic)|geometr(?:y|ic|ical)|matrix|matrices|logarithms?|quadratic|exponents?|exponential|hypotenuse|"
    r"coefficients?|x-axis|y-axis|sine|cosine|factorial|fractions?|numerator|denominator|arithmetic|"
    r"mathematic(?:s|al|ally)|math|maths|multiplication|divisible|divisor|prime numbers?|integers?|rational numbers?|"
    r"inequalit(?:y|ies)|perimeter|circumference|axioms?|summation|scalar|eigen\w*|differentiat\w+|"
    r"standard deviation|asymptot\w+)\b", re.I)
# Strict lexicon: terms that are almost exclusively mathematical.
MATH_STRICT = re.compile(
    r"\b(?:equations?|theorems?|lemmas?|polynomials?|integrals?|algebra(?:ic)?|calculus|trigonometr(?:y|ic)|"
    r"logarithms?|quadratic|hypotenuse|coefficients?|x-axis|y-axis|numerator|denominator|factorial|"
    r"mathematic(?:s|al|ally)|math|maths|multiplication|divisible|divisor|prime numbers?|rational numbers?|"
    r"real numbers?|inequalit(?:y|ies)|eigen\w*|differentiat\w+|summation|solve for|"
    r"find the (?:value|sum|product|area|volume|perimeter|derivative|slope)|"
    r"word problems?|geometr(?:y|ic)|arithmetic)\b", re.I)

EN_SW = frozenset("the of and to a in is that for it as was with be by on not he this are or his from at which but have an had they you were their we can all".split())
FOR_SW = frozenset("der die das und ist nicht ein eine mit von zu den im für auf le la les et est un une des du que pour dans qui el los las y es una por con para se que della di il che per è nel sono não uma com dos das em os een het van de dat niet op te zijn voor".split())
R_WORD = re.compile(r"[A-Za-zÀ-ɏ']+")


def features(text: str) -> dict:
    n = max(1, len(text))
    words = R_WORD.findall(text)
    lw = [w.lower() for w in words]
    nw = max(1, len(lw))
    kw = nw / 1000.0
    alpha = [c for c in text if c.isalpha()]
    na = max(1, len(alpha))
    nonlatin = sum(1 for c in alpha if ord(c) > 0x24F) / na
    nonascii = sum(1 for c in alpha if ord(c) > 0x7F) / na
    en = sum(1 for w in lw if w in EN_SW) / nw
    fo = sum(1 for w in lw if w in FOR_SW) / nw
    latex = len(R_LATEX.findall(text)) + len(R_DOLLAR_MATH.findall(text)) + len(R_PAREN_MATH.findall(text))
    mathsym = len(R_MATHSYM.findall(text))
    arith = len(R_ARITH.findall(text)) + len(R_ALGEQ.findall(text)) + len(R_FUNC.findall(text))
    mw = len(MATH_WORDS.findall(text))
    ms = len(MATH_STRICT.findall(text))
    code = len(R_CODE.findall(text))
    html = len(R_HTML.findall(text))
    brace = len(R_BRACE.findall(text))
    codekw = len(R_CODEKW.findall(text))
    fence = len(R_FENCE.findall(text))
    return dict(chars=len(text), alpha=len(alpha), words=len(lw), nonlatin=nonlatin, nonascii=nonascii, en=en, fo=fo,
                latex=latex, mathsym=mathsym, arith=arith, mathwords=mw, mathstrict=ms,
                mathwords_k=mw / kw, mathstrict_k=ms / kw, arith_k=arith / kw, latex_k=latex / kw,
                code=code, html=html, brace=brace, brace_k=brace / (n / 1000.0), codekw=codekw,
                codekw_k=codekw / kw, fence=fence)


def reasons(f: dict) -> list[str]:
    """Fail-closed document rules; every reason string is an independent quarantine category."""
    r = []
    # ---- mathematics ----
    if f["latex"] >= 3 or f["mathsym"] >= 8:
        r.append("math_latex_or_symbols")
    if f["arith"] >= 8 or f["arith_k"] >= 4.0:
        r.append("math_arithmetic_expressions")
    if f["mathstrict_k"] >= 5.0 or f["mathstrict"] >= 25:
        r.append("math_lexicon_strict")
    elif f["mathwords_k"] >= 14.0 and f["mathwords"] >= 12:
        r.append("math_lexicon_broad")
    # ---- code / markup ----
    if f["code"] >= 3 or f["fence"] >= 2 or f["html"] >= 5 or f["brace"] >= 12 or (f["brace_k"] >= 3.0 and f["brace"] >= 6):
        r.append("code_or_markup")
    if f["codekw_k"] >= 12.0 and f["codekw"] >= 10:
        r.append("code_topic_lexicon")
    # ---- non-English ----
    if (f["alpha"] >= 40 and f["nonlatin"] > 0.10) or (f["words"] >= 20 and f["fo"] > 0.10 and f["fo"] > f["en"]):
        r.append("non_english")
    elif f["words"] >= 20 and f["nonascii"] > 0.08:
        r.append("non_english_accent_density")
    elif f["words"] >= 40 and f["en"] < 0.12:
        r.append("low_english_function_words")
    return r
