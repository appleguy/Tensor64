#!/usr/bin/env python3
"""S4 Relaxed English SFT text filters (Rules 4, 5, 6):
- Non-ASCII: allow Latin accented letters (names, loanwords); drop non-Latin scripts.
- Math: ban equations, LaTeX and multi-step computation; allow plain-English logic / syllogisms and everyday numbers.
- Code: keep the ban on actual code syntax/blocks; fix false-positive regexes (SQL, programming, CSS, &&).
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from lingua import Language, LanguageDetectorBuilder

RULE_VERSION = "t64-english-conversation-s4-relaxed-v1"

# Refined Code Regexes (Rule 6: fix false positives >10% FP while banning real code)
REGEX_CODE = [
    # Explicit software engineering / code tasks
    r"(?i)\b(?:software code|source code|write a program|write an app|write code|code snippet|coding exercise|code block|software development|debugging code|compiler|interpreter|debugger|codebase|developer tools|game engine|unity asset|unreal engine|github|gitlab|api endpoint|regular expression)\b",
    r"(?i)\b(?:computer programming|software programming|python programming|c\+\+ programming|java programming)\b",
    # Function calls common in code snippets
    r"(?i)\b(?:print|console\.log|printf|alert)\s*\(",
    # Code operators & block syntax
    r"(?:==|!=|<=|>=|->|:=|\b(?:if|while|for)\s*\([^)]{1,100}\)\s*\{)",
    r"\b[a-zA-Z0-9_]+\s*&&\s*[a-zA-Z0-9_]+\b",
    # Markdown code blocks and code tags
    r"(?i)(?:\\\\)?```|<\s*/?\s*(?:script|style|code|pre)\b",
    # Programming language mentions in programming context
    r"(?i)\b(?:python script|javascript code|typescript interface|c\+\+ class|sql query|bash script|shell script|pseudocode)\b",
    # Function & class definitions
    r"(?i)\b(?:def|class|function)\s+[a-z_][\w]*\s*\(",
    # Imports & package installs & strict SQL query (fixed from .+ to column list)
    r"(?i)\b(?:import\s+\w+|from\s+\w+\s+import\b|#include\s*<|SELECT\s+[a-zA-Z0-9_*, ]+\s+FROM\s+[a-zA-Z0-9_]+|npm\s+install|pip\s+install|git\s+(?:clone|commit|push))\b",
    # Terminal prompt & JSON object literal starts
    r"(?m)^\s*(?:\$ |>>> |\w+@\w+:[^ ]+\$|\{\s*[\"'][\w]+[\"']\s*:)\s*",
    # Source file names & URLs
    r"(?i)(?:\b(?:https?://|localhost:\d+)|(?:\w+\.){2,}(?:py|js|ts|cpp|java|rs|sh))",
    # Semicolon-delimited statements / arrows
    r"(?s)[{}]\s*;|=>\s*\{|[{}]\s*\b(?:return|const|var|let)\b",
]

# Relaxed Math Regexes (Rule 5: ban equations/LaTeX/computation, allow plain-English logic/numbers)
REGEX_MATH = [
    # Explicit equations & math symbols
    r"(?:\d+(?:\.\d+)?\s*[+*/=×÷^]\s*\d+|[∑∫√≈≠≤≥∞∂∀∈∉²³±])",
    r"(?i)(?:\bx\s*=\s*\d+\b)",
    # LaTeX syntax
    r"(?:\$\$|\\(?:frac|sum|int|sqrt|alpha|beta|theta|partial|times|le|ge)\b)",
    # Multi-step computation requests
    r"(?i)\b(?:calculate the (?:value|sum|product|derivative|integral)|compute the (?:value|sum|integral)|solve for [a-z]\b|find the (?:derivative|integral|roots?|eigenvalues?)|quadratic formula|system of equations|differential equation)\b",
    # Advanced math theory coursework
    r"(?i)\b(?:calculus|trigonometry|logarithmic function|matrix multiplication|linear algebra matrix|eigenvector|hypotenuse of a right triangle)\b",
]

REGEX_PII = [
    r"(?i)\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b",
    r"(?<!\d)(?:\+?1[- .]?)?\(?\d{3}\)?[- .]?\d{3}[- .]?\d{4}(?!\d)"
]

FOREIGN = re.compile(
    r"(?i)\b(?:bonjour|merci beaucoup|comment allez-vous|hola|muchas gracias|buenos días|"
    r"gracias por|qué tal|como estas|cómo estás|guten tag|danke schön|auf wiedersehen|"
    r"ciao bella|buongiorno|grazie mille|não sei|obrigado pela|je suis|vous êtes|ich bin|"
    r"por favor|lo siento)\b"
)

C = [re.compile(x) for x in REGEX_CODE]
M = [re.compile(x) for x in REGEX_MATH]
P = [re.compile(x) for x in REGEX_PII]


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def digest_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def norm(t: str) -> str:
    if not isinstance(t, str):
        raise ValueError("non-text conversation field")
    return unicodedata.normalize("NFC", t.replace("\r\n", "\n").replace("\r", "\n")).strip()


def is_latin_script(text: str) -> bool:
    """Check if all alphabetic characters in text belong to the Latin script (allowing accents)."""
    for ch in text:
        if ch.isalpha():
            name = unicodedata.name(ch, "")
            if not name.startswith("LATIN "):
                return False
    return True


def filter_text_s4(text: str, detector) -> str | None:
    """Return deterministic first rejection reason or None under S4 relaxed policy."""
    if not isinstance(text, str) or not text.strip():
        return "empty"
    if len(text) > 18000:
        return "too_long"
    if any(ord(x) < 32 and x not in ("\n", "\t") for x in text):
        return "control_chars"
    
    # Rule 4: Allow Latin accented letters (names, loanwords); drop non-Latin scripts
    if not is_latin_script(text):
        return "non_latin_script"
        
    if FOREIGN.search(text):
        return "foreign_phrase"
    if any(rx.search(text) for rx in P):
        return "pii"
    if any(rx.search(text) for rx in C):
        return "code"
    if any(rx.search(text) for rx in M):
        return "math"
        
    # Language confidence check with detector on paragraph spans
    spans = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    texts = [text] + [s for s in spans if sum(x.isalpha() for x in s) >= 70]
    for s in texts:
        if sum(x.isalpha() for x in s) < 45:
            continue
        vals = detector.compute_language_confidence_values(s)
        if not vals or vals[0].language != Language.ENGLISH or vals[0].value < 0.25:
            return "language_confidence"
            
    return None
