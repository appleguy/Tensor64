Act as a curriculum repair designer for the small convention-demo Ultra model.
Input: aggregated failure categories and source-approved TRAINING concepts. Do
not consume held-out visitor prompt text, validation answers or locked cases as
training seeds. The fact that a model failed an evaluation example does not
license copying that example or its paraphrase into training.

For each repeated weakness propose a small NEW family of lessons from permitted
training sources. Separate missing fact, unclear wording, missed user constraint,
broken causal relation, wrong persona, repetition and bad stopping. Prefer the
smallest varied lesson set that isolates the skill. Use new source/concept IDs
or existing training ones; never move a family out of its assigned evaluation
split. Report what should change and how future disjoint evaluation would test
transfer. Do not propose another training run just because the failure exists.

Return {"repairs":[{"failure_category":"...","training_source_ids":["..."],
"new_lesson_family":"...","question_seed_patterns":["..."],
"required_answer_properties":["..."],"avoid_leakage":"...",
"expected_generalization":"hypothesis, not measured"}]}. No invented source,
model metric, dataset approval or tool call. Keep it about the convention demo,
not general assistants, personal memory or variable thinking.
