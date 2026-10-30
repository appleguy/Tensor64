# Local-model use: author and critic, not a new service

The kit itself makes zero inference or network calls. Paste a prepared prompt
into an existing local-model chat, or pass that prompt to your current admitted
batch runner. Do not load another heavyweight model onto a host that already
has one, and do not change global inference settings for this task.

Authoring may use your strongest instruction-following local model; it need not
be the exact-Base distillation teacher. If available, a separate critic model or
fresh context can reduce simple self-approval. It does not establish independent
factual verification. The Base8B teacher scores accepted text later, through the
existing SCO-278/139 path and exact checkpoint/tokenizer/projection binding.

Reasonable initial manual settings, not measured optima:
- Author: moderate sampling diversity, around temperature 0.6–0.8 if the runner
  actually honors it. Eight records per call; enough output budget for 8 concise
  examples plus evidence, often 3,000–6,000 output tokens.
- Critic: low sampling diversity, around 0–0.2 if supported; use a fresh context,
  the same actual sources and candidate hashes. No self-awarded acceptance in
  the author call.
- Repair: modest or low diversity; fix defects rather than expanding the topic.

Do not copy hidden reasoning into the dataset. A reasoning model may think
internally, but the final emitted object must match the schema. Raw responses
are kept separately; invalid JSON, truncation and unsupported evidence are not
silently cleaned into accepted examples. Split and source identities come from
the local packet, not model text.

Begin with 2–4 packets and inspect examples. Then use 8–16 records per call with
the same source family. Large calls are not inherently better. On a deterministic
failure, repair the cause rather than restarting the same prompt indefinitely.
Current format/topic weights are targets for accepted assistant TOKEN counts,
not a demand to accept low-quality examples merely to fill a category.
