# Bounded teacher continuation for G2-B

CPU-only planner and reducer; not a GPU cache writer. `planner.plan_window`
returns, for every supported labelled ordinary token, the native prompt through
the last teacher-token boundary, the remaining bytes to heal, and observed
student suffix bytes. Teacher-token boundaries come from canonical encoding of
the whole observed segment; this is token healing, not a sum over possible
encodings of the observed context. Each BOS and every other student control
ends a segment; a new segment starts with the teacher BOS. A control label,
invalid UTF-8/teacher round-trip, or non-adjacent replay label is CE-only.
This deliberately also resets on EOS/EOT/role/think controls rather than
inventing an equivalence between the two control vocabularies.

`bounded.traverse` lazily queries full native distributions. Each path is a
sequence of original teacher token IDs appended to the planned prompt. At a
position it consumes the required healing bytes, then walks a student byte trie
until the longest matching student piece is determined. It prioritizes the
highest-probability unresolved path; the budget includes the root. Every
unvisited path, uncovered byte, and incomplete healing is retained as
unresolved. Failed healing is rejected. Teacher added/special/non-byte IDs
terminate in an excluded bucket, and that mass is globally conditioned out
along with paths failing healing. Each conditional head must contain the whole
native vocabulary and sum to one within serialization tolerance. Missing rows or
NaNs are rejected. Bounds are conservative when unexpanded paths may still fail
healing or terminate in a control. This rule removes specials at **any** queried
depth, not only at the root; `special_mass` records each queried head's raw
special fraction and `excluded` the path-weighted excluded probability.

`reduce_top32` sorts the *lower bounds*; uncertainty can change the actual
ranking. Its tail is the sum over all other lower bounds, and `[0,u]` is the
unresolved interval. Each selected row's upper bound is its lower plus `u`;
tail upper is tail lower plus `u`. These intervals share the same unresolved
mass and must not be summed as if independent. `reference.numpy_reference`
independently materializes tree transitions and uses NumPy `bincount` to check
the reduction. It is for CPU correctness checks, not production execution.

The student tokenizer is a ByteLevel BPE, but the requested target is the
lead-defined longest-vocabulary-prefix proxy, **not** its BPE segmentation.
`measure.py` reports their observed agreement only where available replay bytes
determine the longest match. The replay scan is exhaustive by default; full
head traversals are sampled systematically to bound CPU time. Sample statistics
are estimates, not real teacher-logit measurements or guarantees about unseen
positions. An all-zero-allowed-mass head or a wholly rejected healing prefix
returns unresolved=1 rather than inventing a distribution.

Run the focused tests with:

```
python -m unittest discover -s experiments/teacher_transfer_v1/kd_bounded_v1 -p 'test_*.py'
```

`measure.py --help` describes replay and tokenizer inputs. It verifies the
replay SHA-256 manifest and student-tokenizer binding. The code requires NumPy
and Hugging Face `tokenizers`, matching the existing teacher-cache tools. The
GPU writer must supply full logits/probabilities for the *exact* planned
native-ID histories, perform adaptive batching/KV reuse, preserve uncertain
mass and masks, and decide how its loss consumes these interval targets; this
change does not implement or launch a cache build.

For the pilot input, the HF tokenizer SHA-256 is `623c3456...`; its
length-prefixed token and merge-list SHA-256s are `6bd32602...` and
`8e45555d...`, respectively, identical to the Base GGUF metadata. The Base
GGUF declares BOS=1/EOS=11; the HF config declares EOS=2. Both EOS IDs are
excluded, as are all added/control IDs; neither is translated to a student
control. The pilot replay manifest is `c8ec69ac...`.
