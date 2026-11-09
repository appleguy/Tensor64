# Tokenizer choice: partial compression measurements

These 48 factory answers were used **both for selection and measurement**; they are not a held-out score or a basis for choosing a tokenizer. Nine student controls and 256 byte bases are included. Inputs are decoded unlabelled prompt tokens, outputs decoded non-masked labels; controls omitted. Dataset and candidate hashes are in the JSON. No model weights or GPU used.

| Nemotron post candidate | output bytes/token | input bytes/token |
|---|---:|---:|
| subset 2048 | 4.402 | 2.641 |
| subset 4096 | 4.757 | 3.298 |
| subset 8192 | 4.868 | 3.651 |
| subset 12288 | 4.910 | 3.778 |
| subset 16384 | 4.957 | 3.894 |
| subset 24576 | 4.973 | 4.061 |
| p1_v1 16384 | 4.571 | 4.141 |

Restricted encoding uses the source pretokenizer, source-ranked eligible merges and source byte decoder, but disables the teacher's `ignore_merges` whole-piece shortcut. This is not the teacher encoder or a guarantee of teacher-boundary refinement. The selector ranks teacher-emitted pieces by frequency and adds their first-ranked ancestry if it fits, then fills remaining capacity with source pieces in ID order. It retains every source-ranked merge with selected operands and result. Raw tokenizers and per-candidate receipts are in private `working/tokenizer_choice_v1/`.

No Pareto frontier or winner can be established: posterior KD requires actual full-head probabilities (not available in no-weights scope); N64 head/softmax latency and body timing were not obtained. Other teachers, new native-trained controls, general-text and story/chat/persona output samples, fit, first-hop and bounded-KD comparisons remain unmeasured. Do not interpret token compression as KD exactness or actual answer quality. A trained probe cannot be selected responsibly before those measurements and independent holdout are available.
