"""Local hash and delimiter checks when PowerShell is unavailable."""
import hashlib
import re
import unittest
from pathlib import Path

BASE = Path(__file__).parent
TRAINER = BASE.parents[2] / 't64_quality' / 'train_t64cs.py'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def delimiters(text):
    stack, quote, comment = [], None, False
    pairs = {')': '(', ']': '[', '}': '{'}
    i = 0
    while i < len(text):
        c = text[i]
        if comment:
            if c == '\n':
                comment = False
        elif quote:
            if c == '`' and quote == '"':
                i += 1
            elif c == quote:
                if quote == "'" and i + 1 < len(text) and text[i + 1] == "'":
                    i += 1
                else:
                    quote = None
        elif c == '#':
            comment = True
        elif c in "'\"":
            quote = c
        elif c in '([{':
            stack.append(c)
        elif c in ')]}':
            if not stack or stack.pop() != pairs[c]:
                return False
        i += 1
    return not stack and quote is None


class JobsTest(unittest.TestCase):
    def test_hashes_and_balanced_syntax(self):
        for number, arm, gpu in ((340, 'p16', 0), (341, 'c16', 1)):
            text = (BASE / f'{number}-e3v2-train-{arm}.ps1').read_text()
            self.assertTrue(delimiters(text))
            self.assertIn(f'# GPU{gpu}_QUEUE_NEED_BYTES=0', text)
            self.assertIn('--e3v2-resume --e3v2-checkpoint-every 250 --e3v2-prefetch --e3v2-global-target-ce', text)
            self.assertEqual(re.search(r"\$trainer='([0-9a-f]{64})'", text)[1], digest(TRAINER))
            entries = re.findall(r"\(Join-Path \$folder '([^']+)'\)='([0-9a-f]{64})'", text)
            self.assertEqual(len(entries), 7)
            for name, value in entries:
                self.assertEqual(value, digest(BASE / name))
        for number, arm, gpu in ((350, 'p16', 0), (351, 'c16', 1)):
            text = (BASE / f'{number}-e3v2-eval-{arm}.ps1').read_text()
            self.assertTrue(delimiters(text))
            self.assertIn(f'# GPU{gpu}_QUEUE_NEED_BYTES=0', text)
            self.assertIn('ae2057d90d0c8d1416d1b90ac8057d698c681ca42729052d80825edcfe545d3c', text)
            self.assertIn('2acb441d3d4d70a17d1e12658a47d3f7c1e6f0d6fcea501a96d0225dc684c856', text)
