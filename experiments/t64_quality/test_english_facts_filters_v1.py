"""CPU-only tests for programming quarantine, protected facts, and SFT hashes."""
from __future__ import annotations
import hashlib
import unittest
from experiments.t64_quality.filter_programming_documents_v1 import assess,canonical
from experiments.t64_quality.filter_existing_sft_no_programming_v1 import content_spans
from experiments.t64_quality.build_document_disjoint_corpus_v2 import doc_text_spans
from experiments.t64_quality.merge_document_corpora_v2 import ALLOWED_PRETRAIN

class EnglishFactsFiltersV1(unittest.TestCase):
 def test_exclude_programming_languages_and_snippets(self):
  for s in [
   "A Python programming tutorial describes how to write a program.",
   "C++ sample code using loops.",
   "Here is a code snippet with syntax for JavaScript.",
   "def greet(name):\n    return name",
   "Write a compiler in Rust programming language.",
   "The package.json file contains scripts.",
   "How to use a git repository to develop software."]:
   self.assertIsNotNone(assess(s,{}),s)
 def test_protect_english_facts_and_mathematics(self):
  for s in [
   "The Python snake inhabits subtropical forests and eats small mammals.",
   "The Pacific Ocean covers a substantial fraction of Earth's surface.",
   "A rational number is expressible as the quotient of two integers.",
   "The Nintendo 64 was released in Japan in 1996.",
   "History of the Java island volcano and cultural traditions.",
   "Literature explores narrative perspective, characters, and language."]:
   self.assertIsNone(assess(s,{}),s)
 def test_source_hostname_quarantine(self):
  self.assertEqual(assess("A long encyclopedia page",{"origin_url":"https://github.com/example/repo"}),"programming_source_host")
 def test_dialogue_hash_matches_builder(self):
  row={"messages":[{"role":"user","content":"Name the capital city of Japan."},
    {"role":"assistant","content":"Tokyo is Japan's capital."}]}
  fmt=content_spans(row["messages"])
  self.assertEqual(hashlib.sha256(fmt.encode()).hexdigest(),doc_text_spans(row)[1])
 def test_nonprogramming_family_only(self):
  self.assertEqual(ALLOWED_PRETRAIN,{"general","stories","reasoning"})
  self.assertFalse(any(x in ALLOWED_PRETRAIN for x in ("technical","retro","instruction","dialogue")))
if __name__=="__main__":unittest.main()
