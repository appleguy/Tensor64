#!/usr/bin/env python3
"""Constraint parsing + verification for the S2-IF (instruction-following) SFT candidate.

Parses the IFEval-style constraint sentences of a smol-constraints prompt into (type, check) pairs, verified with the OFFICIAL
google-research instruction_following_eval checkers (path via env T64_IFEVAL_DIR = dir containing the `instruction_following_eval` package,
nltk data via NLTK_DATA).  A prompt is `parsed` only if (a) >=1 constraint was recognised and (b) no constraint-like cue words remain in
the residual text once the recognised spans are removed (so an unrecognised constraint can never be silently ignored).
Truncation safety = re-running the same checks on the truncated response.  Used by build_s2if_candidate_v1.py.
"""
from __future__ import annotations

import os
import re
import sys

_R = None


def _registry():
    global _R
    if _R is None:
        d = os.environ.get("T64_IFEVAL_DIR", "/Volumes/NVM/Tensor64-Private/working/t64q1/ifeval_official_20261015")
        os.environ.setdefault("NLTK_DATA", d + "/nltk_data")
        sys.dont_write_bytecode = True
        sys.path.insert(0, d)
        from instruction_following_eval import instructions_registry as R
        import langdetect
        langdetect.DetectorFactory.seed = 0  # the official lowercase/capital checkers call langdetect (nondeterministic without a seed)
        _R = R
    return _R


def official(iid, **kw):
    def f(resp):
        ins = _registry().INSTRUCTION_DICT[iid](iid)
        ins.build_description(**kw)
        return bool(resp.strip() and ins.check_following(resp))
    return f


NUMW = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
REL = r"(at least|less than|fewer than|exactly|no more than|at most)"


def _n(s):
    s = s.lower()
    return int(s) if s.isdigit() else NUMW[s]


def _rel_checks(kind, rel, n, iid, key):
    """Map (rel, n) to official at least / less than checks; official ids only know 'at least' and 'less than'."""
    rel = rel.lower()
    if rel == "at least":
        return [(kind, official(iid, relation="at least", **{key: n}))]
    if rel in ("less than", "fewer than"):
        return [(kind, official(iid, relation="less than", **{key: n}))]
    if rel in ("no more than", "at most"):
        return [(kind, official(iid, relation="less than", **{key: n + 1}))]
    if rel == "exactly":
        return [(kind, official(iid, relation="at least", **{key: n})), (kind, official(iid, relation="less than", **{key: n + 1}))]
    return None


def _split_list(s):
    s = s.strip().strip(".")
    s = re.sub(r"^\[|\]$", "", s)
    items = re.split(r",\s*(?:and\s+)?|\s+and\s+", s)
    out = []
    for x in items:
        x = x.strip().strip('"\'*[]').strip()
        if x:
            out.append(x)
    return out


CUE = re.compile(
    r"(?i)(\bat least\b|\bat most\b|\bno more than\b|\bless than\b|\bfewer than\b|\bexactly\b|\bparagraphs?\b|\bbullets?\b|\bmarkdown\b|"
    r"\bplaceholders?\b|\blowercase\b|\bcapital (?:letters|words)|\bcomma|\btitle\b|\bkeywords?\b|\bthe word\b|\bthe letter\b|\bfinish your\b|\bend your\b|"
    r"\bpostscript\b|\bp\.s\b|\bjson\b|\bsections?\b|\bhighlight|\bwords\b|\bsentences?\b|\bwrap\b|\bquotation|\buppercase\b|\bseparated\b|"
    r"\bformat\b|\bnumber of\b|\bcharacters?\b|\bwritten\b|\bresponses\b|\brepeat\b|\bstart with\b|\bbegin with\b|"
    r"\b\d+\s+(?:items?|points?|steps?|examples?|tips?|ways?|lines?)\b)")


def parse(prompt: str):
    """Return (constraints, residual_cue) ; constraints = list of (type, check_fn)."""
    t = prompt
    out = []
    # template-junk normalisation: "[relation] [num_words] words. (relation: at least, num_words: 150)"
    m = re.search(r"\[relation\]\s*\[num_words\]\s*words\.?\s*\(relation:\s*([a-z ]+),\s*num_words:\s*(\d+)\)", t)
    if m:
        t = t.replace(m.group(0), f"{m.group(1)} {m.group(2)} words.")
    if re.search(r"\[(?:relation|num_words|num_sentences|num_paragraphs|num_bullets|keyword|N|n)\]", t):
        return [], "unfilled_template_slot"
    spans = []

    def eat(rx, flags=re.I):
        nonlocal t
        res = list(re.finditer(rx, t, flags))
        for mm in reversed(res):
            t = t[:mm.start()] + " " + t[mm.end():]
        return list(reversed(res)) if res else []

    # boilerplate explanations attached to constraints (no constraint content of their own)
    bp = []
    for rx in [r"Paragraphs are separated with the markdown divider:?\s*\*\*\*\.?", r"Use the markdown bullet points such as:?\s*\*\s*This is point \d+\.?",
               r"^\s*\*\s*This is point \d+\.?\s*$", r"i\.e\.\s*\*highlighted section\*\.?", r"\*highlighted section\*\.?",
               r"such as\s*\[[^\]]*\](?:\s*and\s*\[[^\]]*\])?\.?", r"such as\s*<<[^>]*>>\.?", r"No other words should follow this phrase\.?",
               r"Mark the beginning of each section with (SECTION|Section) X(?:, such as:?\s*(?:SECTION|Section) 1)?\.?",
               r"Mark the beginning of each section with (?:SECTION|Section) \d+ and (?:SECTION|Section) \d+\.?"]:
        bp += eat(rx, re.I | re.M)
    div = any("***" in b.group(0) for b in bp if "separated" in b.group(0).lower())
    sect = None
    for b in bp:
        mm = re.search(r"each section with (SECTION|Section)", b.group(0))
        if mm:
            sect = mm.group(1)
    # lowercase / capital / comma
    if eat(r"(?:your |the )?(?:entire )?(?:response|answer)? ?(?:should|must) be in English,? and in all lowercase letters\.?|no capital letters are allowed\.?|"
           r"(?:your )?(?:entire )?(?:response|answer) should be in (?:all )?lowercase letters\.?|in all lowercase letters\.?"):
        out.append(("change_case:lowercase", official("change_case:english_lowercase")))
    if eat(r"(?:your )?(?:entire )?(?:response|answer) (?:should|must) be in English,? and in all capital letters\.?|(?:your )?(?:entire )?(?:response|answer) should be in all capital letters\.?"):
        out.append(("change_case:capital", official("change_case:english_capital")))
    if eat(r"(?:do not|don't) use (?:any )?commas?\.?|in your entire response, refrain from the use of any commas\.?"):
        out.append(("punctuation:no_comma", official("punctuation:no_comma")))
    # N paragraphs
    for mm in eat(r"(?:the |your )?(?:response|answer)?\s*(?:must|should)? ?have (\w+) paragraphs?\.?|there should be (\w+) paragraphs?\.?|(?:the |your )?(?:response|answer) (?:must|should) contain (\w+) paragraphs?\.?"):
        n = _n(next(g for g in mm.groups() if g))
        if div:
            out.append(("paragraphs:exact_divider", official("length_constraints:number_paragraphs", num_paragraphs=n)))
        else:
            out.append(("paragraphs:exact", (lambda n: lambda r: len([p for p in re.split(r"\n\s*\n", r.strip()) if p.strip()]) == n)(n)))
    # highlights
    for mm in eat(r"(?:and )?highlight at least (\w+) (?:highlighted )?sections?(?: of the \w+)?(?: in your (?:answer|response))? (?:with|using) markdown(?:, i\.e\.)?\.?|(?:with )?at least (\w+) highlighted sections? (?:using|with) markdown"):
        n = _n(next(g for g in mm.groups() if g))
        out.append(("highlight", official("detectable_format:number_highlighted_sections", num_highlights=n)))
    # generic quantity constraints
    for mm in eat(rf"(?:(?:Additionally, |Also, )?(?:your|the) (?:response|answer) (?:should|must) (?:contain|have|include)\s+|(?:Answer|answer) with\s+)?{REL} (\w+) (sentences?|words?|paragraphs?|bullet points?|placeholders?|sections?)(?: long)?"):
        rel, nraw, noun = mm.group(1), mm.group(2), mm.group(3).lower()
        try:
            n = _n(nraw)
        except KeyError:
            return [], "unparsed_quantity"
        if noun.startswith("sentence"):
            cs = _rel_checks("length_sentences", rel, n, "length_constraints:number_sentences", "num_sentences")
        elif noun.startswith("word"):
            cs = _rel_checks("length_words", rel, n, "length_constraints:number_words", "num_words")
        elif noun.startswith("paragraph"):
            if rel.lower() == "at least":
                cs = [("paragraphs:at_least", (lambda n: lambda r: len([p for p in re.split(r"\n\s*\n|\*\*\*", r.strip()) if p.strip()]) >= n)(n))]
            else:
                cs = None
        elif noun.startswith("bullet"):
            if rel.lower() == "exactly":
                cs = [("bullets:exact", official("detectable_format:number_bullet_lists", num_bullets=n))]
            elif rel.lower() == "at least":
                cs = [("bullets:at_least", (lambda n: lambda r: len(re.findall(r"(?m)^\s*[\*\-]\s", r)) >= n)(n))]
            else:
                cs = None
        elif noun.startswith("placeholder"):
            if rel.lower() == "at least":
                cs = [("placeholders", official("detectable_content:number_placeholders", num_placeholders=n))]
            elif rel.lower() == "exactly":
                cs = [("placeholders", (lambda n: lambda r: len(re.findall(r"\[.*?\]", r)) == n)(n))]
            else:
                cs = None
        elif noun.startswith("section"):
            cs = None
        if cs is None:
            return [], "unparsed_quantity"
        out += cs
    # sections
    for mm in eat(r"(?:The |Your )?(?:response|answer) (?:must|should) have (\w+) sections?\.?"):
        n = _n(mm.group(1))
        out.append(("sections", official("detectable_format:multiple_sections", section_spliter=sect or "SECTION", num_sections=n)))
    for mm in eat(r"(?:Do not|do not|Avoid|avoid)(?: using| use)?(?: use)? the words? [\"]([^\"]+)[\"](?: in your (?:response|answer))?\.?"):
        out.append(("keywords:forbidden", official("keywords:forbidden_words", forbidden_words=[mm.group(1)])))
    # title
    if eat(r"(?:Additionally, |Also, )?(?:your|the) (?:answer|response) must contain a title, wrapped in double angular brackets\.?"):
        out.append(("title", official("detectable_format:title")))
    # postscript
    for mm in eat(r"(?:At the end of your response, please explicitly add a postscript starting with|Include a postscript starting with|add a postscript starting with|Provide a postscript starting with|include a postscript starting with|Also, include a postscript starting with)\s*[\"*]*(P\.P\.S\.?|P\.S\.|p\.s\.)[\"*]*[\.\s]*", re.I):
        mk = mm.group(1)
        mk = "P.P.S" if mk.lower().startswith("p.p.s") else "P.S."
        out.append(("postscript", official("detectable_content:postscript", postscript_marker=mk)))
    # end phrase
    for mm in eat(r"Finish your response with this exact phrase:?\s*(\[[^\]]+\]|\"[^\"]+\"|[^\n]+?)(?:\.|\n|$)", re.I):
        ph = mm.group(1).strip().strip('"').strip()
        ph = re.sub(r"^\[|\]$", "", ph).strip()
        out.append(("end_phrase", official("startend:end_checker", end_phrase=ph)))
    # keywords: existence
    lists = {}
    for mm in re.finditer(r"\[(\w+)\] (?:are|is):? ([^.\n]+)", t):
        lists[mm.group(1)] = mm.group(2)
    for mm in eat(r"\[(\w+)\] (?:are|is):? [^.\n]+\.?"):
        pass
    for mm in eat(r"(?<!not )(?<!n't )(?:Include|include|Incorporate|incorporate|includes|containing|contain)\s+(?:the\s+)?keywords?:?\s*(\[[^\]]+\]|[^\n]+?)(?:\s+in (?:the|your) (?:response|answer))?\s*(?:\.|\n|$)"):
        raw = mm.group(1)
        mk = re.fullmatch(r"\[(\w+)\]", raw.strip())
        if mk and mk.group(1) in lists:
            kws = _split_list(lists[mk.group(1)])
        else:
            kws = _split_list(raw)
        if not kws or len(kws) > 8 or any(len(k.split()) > 4 for k in kws):
            return [], "unparsed_keywords"
        out.append(("keywords:include", official("keywords:existence", keywords=kws)))
    for mm in eat(r"(?:Do not|do not|don't) include keywords?:?\s*(\[[^\]]+\]|[^\n]+?)(?:\s+in (?:the|your) (?:response|answer))?\s*(?:\.|\n|$)"):
        raw = mm.group(1)
        mk = re.fullmatch(r"\[(\w+)\]", raw.strip())
        kws = _split_list(lists[mk.group(1)] if mk and mk.group(1) in lists else raw)
        if not kws or len(kws) > 8:
            return [], "unparsed_keywords"
        out.append(("keywords:forbidden", official("keywords:forbidden_words", forbidden_words=kws)))
    # word / letter frequency
    for mm in eat(r"(?:In your response, )?the word [\"\[]?(\w+)[\"\]]? should appear (at least|exactly|no more than|less than) (\w+) times?\.?|"
                  r"(?:Use|Incorporate|use) the word [\"\[]?(\w+)[\"\]]? (at least|exactly|no more than) (\w+) times?\.?", re.I):
        g = mm.groups()
        w, rel, nraw = (g[0], g[1], g[2]) if g[0] else (g[3], g[4], g[5])
        n = _n(nraw)
        r2 = rel.lower()
        if r2 == "at least":
            out.append(("keyword_frequency", official("keywords:frequency", keyword=w, frequency=n, relation="at least")))
        elif r2 in ("less than",):
            out.append(("keyword_frequency", official("keywords:frequency", keyword=w, frequency=n, relation="less than")))
        elif r2 == "no more than":
            out.append(("keyword_frequency", official("keywords:frequency", keyword=w, frequency=n + 1, relation="less than")))
        else:
            out.append(("keyword_frequency", official("keywords:frequency", keyword=w, frequency=n, relation="at least")))
            out.append(("keyword_frequency", official("keywords:frequency", keyword=w, frequency=n + 1, relation="less than")))
    for mm in eat(r"(?:In your response, )?the letter [\"\[]?(\w)[\"\]]? should appear (at least|exactly|no more than|less than) (\w+) times?\.?", re.I):
        l, rel, nraw = mm.groups(); n = _n(nraw)
        if rel.lower() != "at least":
            return [], "unparsed_letter"
        out.append(("letter_frequency", official("keywords:letter_frequency", letter=l.lower(), let_frequency=n, let_relation="at least")))
    if not out:
        return [], "no_constraint_recognised"
    resid = re.sub(r"\s+", " ", t)
    # the bare task text may legitimately contain a few cue-ish words; only constraint-looking residue is rejected
    m = CUE.search(resid)
    if m:
        return [], "residual_cue:" + m.group(0).lower()
    return out, None


def verify(constraints, response):
    """Return the type of the first failing constraint, or None."""
    for typ, fn in constraints:
        try:
            ok = fn(response)
        except Exception:
            ok = False
        if not ok:
            return typ
    return None


def types_of(constraints):
    return sorted({t for t, _ in constraints})
