# Repaired Pebble chat models: sample answers to general questions (HOST, guest C core)

t64-lead, 2026-12-01. Repaired weights: `2026-12-01_pebble25_chat_checkpoint_eval.md`. 25M = GPTQ λ=0.01 pack
`b78a4396…`, 10M = W8 pack `a8e1a2b8…`. Prompt `User: {q}\nAssistant: `, 64 new tokens. The host build of the
N64 guest C core was used, not the console. The decoders are greedy, sampled (k 40, T 0.7, rep 1.3, the visit ROM
setting) and cool (k 40, T 0.3, rep 1.2). Answers are excerpts and were not cherry-picked: the same 12 questions,
first run.

| question | 25M greedy | 25M sampled T0.7 | 10M greedy | 10M T0.3 |
|---|---|---|---|---|
| Capital of France? | "France is a country with a population of around 2.5 million…" | "The capital city of France, England is known for its rich cultural heritage…" | "The capital of France is the France-Mexican capital…" | "**Community-led culture**: 1. **Portrait of a Maudlin'**…" |
| 7 × 8? | "7 times 8 is 8 times 8, which is equal to 8…" | "7 times 8 = 5 * 32 / 2…" | "The 7 times 8 is a fraction of the number itself…" | (python code) |
| What causes rain? | "Rain is a natural process that occurs when the sun's rays are dry and warm…" | "When water vapor condenses into turbulent gases…" | "**Rain** is a mix of rain and snow…" | "**Rain** is a crucial component of the daily lives of people…" |
| How do I make a cup of tea? | "…you can use a combination of tea, a teaspoon of sugar, and a teaspo…" | "**Teach me the best method…** First, research your preferences for the type and tastes…" | "**Cup of Tea** 1. **Cup of Tea** 2. …" | "Here's how you can enhance your tea by using a combination of flavo…" |
| What is a black hole? | "A black hole is a small, dense, orbit around a star…" | "**Black Holes** are the smallest and most dense stars in our solar system…" | "A black hole is a gamma-like structure…" | "…a gamma-like object that can be observed…" |
| Say hello in Spanish. | "Hello, I'm sorry for any confusion…" | (python code) | "**Hello!** I'm a bit concerned about the language…" | "**Hello!** I'd love to help you with your Spanish language classes…" |

Reading:
- Both models now write fluent, chat-shaped English with the right register: markdown headings, lists,
  "I'd love to help".
- Facts are mostly wrong (France, 7 × 8, Romeo and Juliet).
- About a third of sampled answers derail into ```` ``` ```` code blocks, a smol-smoltalk style artifact. Many answers
  open with ```` ``` ````.
- Greedy loops ("Cup of Tea" ×3).
- 25M is more on-topic than 10M.

Levers, cheapest first:
- Suppress a leading ```` ``` ```` and code tokens at the start of an answer (decoder-side, free).
- A shorter, fact-dense repair mix instead of smol-smoltalk's code share.
- Retrieval from cart storage (the SNES "fact book" idea, `2026-12-01_tiny_model_prior_art_486_snes.md`).
