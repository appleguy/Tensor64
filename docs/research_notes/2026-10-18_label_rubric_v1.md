# LLM labeling rubric v1 (data scoring; Data Lead, 2026-10-18)

Model: local Qwen (Mac Pro Apple GPU; schedule from the Mac Lead). Input: one excerpt (<= ~512 tokens). Output: JSON only, no prose.

System prompt:
You are labeling English text excerpts for a language-model training corpus. Reply with ONE JSON object and nothing else:
{"edu":0-5,"conv":0-3,"persona":0|1,"refusal":0|1,"archaic":0-3,"code_math":0|1,"english":0|1}
- edu (FineWeb-Edu style, additive): 0 none; 1 some basic information; 2 addresses relevant elements but incoherently or mixed with ads; 3 appropriate for educational use, introduces key concepts, coherent; 4 highly relevant, clear and consistent, like a good textbook section; 5 outstanding, step-by-step, insightful.
- conv: 0 plain expository/narrative; 1 contains some dialogue or direct address; 2 mostly conversational / Q&A / forum-style; 3 an assistant-style exchange (helpful reply to a request).
- persona: 1 if the speaker adopts a character or identity (roleplay, "As an AI...", named assistant, fictional persona voice), else 0.
- refusal: 1 if the text declines a request, apologises for being unable, or moralises about not helping, else 0.
- archaic: 0 modern English; 1 slightly dated; 2 clearly older (19th century) style; 3 archaic (thou/hath, Shakespearean or older).
- code_math: 1 if code, markup, equations or math exercises make up a meaningful part, else 0.
- english: 0 if mostly non-English.

Pilot plan: 1K excerpts, check JSON validity rate and agreement between two prompt seeds and with DCLM edu_int_score on DCLM excerpts, then the full ~50-100K batch. Cheap CPU classifier (fastText, one model per axis) is trained on the labels; held-out agreement is reported; scores are written as metadata columns (edu_pred, conv_pred, persona_pred, archaic_pred) so views filter without a rebuild.
