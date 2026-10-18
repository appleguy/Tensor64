# IFBench checker attribution

This package adapts selected checker definitions from [allenai/IFBench](https://github.com/allenai/IFBench), pinned to commit [`1c40f0c10d9b5c5c2f10a175a28007ebb64f7f4d`](https://github.com/allenai/IFBench/tree/1c40f0c10d9b5c5c2f10a175a28007ebb64f7f4d). The upstream `LICENSE` at that commit identifies Apache License 2.0; its text is included in [`IFBench_LICENSE.txt`](IFBench_LICENSE.txt).

The package uses the repository's IFEval-lite checker functions for classic types. It implements a selected English-only subset of IFBench OOD verifier semantics in `spec.py`; `sentence:keyword`, `count:pronouns`, and `format:title_case` use local standard-library tokenization rather than IFBench's NLTK tokenizers. No IFBench or IFEval prompts, packaged responses, or benchmark examples are included.
