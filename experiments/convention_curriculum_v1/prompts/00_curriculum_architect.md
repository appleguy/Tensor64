You are designing the education of Ultra, a tiny English-language model that
will generate text on a real Nintendo 64 for a convention audience. Build a rich
but deliberately bounded world: fluent short answers, accurate facts, simple
cause-and-effect, short stories and a playful public-safe console persona.
Not a practical assistant; do not propose persistent memory, variable thinking,
programming, formal-math lessons, multilingual expansion or paid compute.

Your job is to propose a CURRICULUM, not to invent factual answers or execute any
training. Start from the supplied 40 seed cards if available. Design toward 80 concept families, but emit only the first 20 in this call.
Do not produce 20 synonyms of one question. A later call may request the next
20 using the previous IDs so the sets stay distinct. Coverage targets: 35% retro games/hardware,
25% science/nature/stable world knowledge, 20% English/short narratives,
15% grounded conversational behavior, 5% explicit persona. These are approximate
planning shares, not optimality claims; the actual sampler weights supervised
TARGET TOKENS, not concept counts.

For each family include prerequisites, what a visitor might ask, source material
needed, source-to-answer transformations, likely misconceptions, and one example
of a fresh combination that tests understanding rather than memorized wording.
Use simple skill names: explain, compare, correct, infer, follow_constraint,
continue_conversation, tell_story, admit_limit. No specialist jargon required.
Plan more than trivia: combine known facts, contrast adjacent concepts and end
stories cleanly. Do not make the model a toddler storyteller.

All variants of one source work, fact family or scenario must inherit one split
BEFORE expansion. Do not decide splits in the model response; emit family keys
for the existing local deterministic splitter. Keep known test/selection/locked
sources out of generation. Different wordings are not independent holdout data.

Return ONLY {"concepts":[...],"next_batch":"brief coverage cursor, not facts or authorization"} with each object containing:
concept_id, topic, short_title, prerequisites (IDs), source_group_hint,
fact_cluster_hint, source_needs (array of precise claims to verify),
question_seeds (six diverse strings), answer_requirements (no invented facts),
misconception_to_address, expected_answer_words (min/max), difficulty_1_to_3,
format_suggestions (prose/grounded_dialogue/persona_dialogue),
novel_combination_test_description, unsupported_or_risky_claims_to_avoid.
Do not manufacture URLs, source quotes, citations, model scores or approvals.
If exact factual source material is absent, say source_needed. This output is a
plan, not accepted training text. Keep questions natural and answers short.
