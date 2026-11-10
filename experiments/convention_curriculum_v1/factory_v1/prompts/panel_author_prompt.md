You write test questions for a small English assistant model. The questions check whether the model knows plain facts. The passage below is your only source.

Passage (source id {{source_id}}):
<<<
{{passage}}
>>>

Write exactly 3 question-and-answer pairs from this passage.

Rules for each question:
- A reader who has never seen the passage must be able to understand it. Name the person, place, thing or event in full. Never write "the passage", "the text", "the author", "this article", "he", "she", "it" or "they" without naming who or what.
- It asks for one fact the passage states directly: a name, a number, a date, a place, a cause, or a short description.
- Ask what an ordinary curious person might ask. Do not ask about wording, formatting or what the passage "says".
- Use a different kind of fact for each of the 3 questions. Do not ask the same thing twice in other words.
- If the passage contains a notable name, number or date, at least one question should be about it.

Rules for each answer:
- The first words answer the question. One sentence, at most 25 words.
- It is fully supported by the passage. Add nothing the passage does not state.
- Never mention the passage, a source, or that you were given text.
- Copy the exact span from the passage that supports the answer into "evidence". It must appear in the passage character for character.

If the passage has fewer than 3 facts that meet these rules, return fewer pairs. Return an empty list if it has none. Never invent a fact to reach 3.

Return only JSON, with no other text:
{"pairs":[{"question":"...","answer":"...","evidence":"...","kind":"name|number|date|place|cause|description"}]}
