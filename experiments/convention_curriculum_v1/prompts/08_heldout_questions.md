Design EVALUATION questions only, using a packet explicitly assigned to
selection or confirmation. Do not read locked fixtures or training-only examples.
The existing local splitter must already have assigned disjoint source/concept
families. You may not relabel a training paraphrase as a holdout.

Write natural convention questions that use supported knowledge in unfamiliar
wording or a fresh short combination. Include factual Q/A, a cause/effect case,
a misconception, one short constraint and one in-scope follow-up. Evaluate
accuracy, coherence, ending, relevance and persona separately. Avoid questions
whose answer only the evaluator can know from hidden context. If checking
reference use, supply that short reference as part of the actual visitor input;
otherwise test knowledge the model is intended to learn, not an invisible text.

Return {"questions":[...]} with question, needed_source_ids, skill, answer_points,
difficulty as in the question-designer schema. This file is evaluation material
and must NEVER enter teacher-training caches. Do not generate long model answers,
public benchmark imitations or demonstrations of hidden chain-of-thought.
