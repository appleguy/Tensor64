Return exactly one JSON object with a "records" array. No code fence or
commentary. Return exactly COUNT records. Each record has exactly these keys:
{
  "candidate_id":"PACKET_ID-001",
  "record_type":"qa",
  "topic":"TOPIC_FROM_PACKET",
  "skill":"explain_cause",
  "difficulty":2,
  "style":"plain",
  "truth_mode":"factual",
  "messages":[{"role":"user","content":"A natural visitor question?"},
              {"role":"assistant","content":"A short complete answer."}],
  "evidence":[{"source_id":"SOURCE_ID", "quote":"An exact supporting substring from source text.",
               "target_span":"The exact answer substring this evidence supports."}],
  "parent_candidate_id":null
}
Allowed record_type: qa, dialogue, prose, story, scope. Allowed style: plain or
ultra. Allowed truth_mode: factual, fiction, persona_policy, scope. Difficulty is
1, 2 or 3. Dialogue is user/assistant or user/assistant/user/assistant. Prose and
story are one assistant message. There are NO system/tool messages in generated
records. Do not output split, role, source approval, hashes or reviewer verdicts;
the local program binds those. Use the supplied packet_id, topic and count.
Every material checkable answer claim must be covered by source evidence. Quotes
and target_span must be literal substrings, not invented citations. Evidence is
metadata only, not part of the student's reply. Fiction must use a fiction
premise; roleplay identity must use a persona-policy source. A quoted statement
is not necessarily true: inspect whether the source supports it in context.
