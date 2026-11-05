This is T-39's bounded text-calibration driver, separate from the unfinished
T-25 author/critic factory. It uses T-25's ephemeral Codex transport convention
with explicit model and effort, and never forks its Sonnet route or integrator.
The current evidence is partial; see MATRIX.md.

Build on the detected M2 Ultra host with `GOARM64=v8.5 go build -trimpath`.
Keep the binary under `/Volumes/NVM/AI_Agent_Runtime/tmp/`. Run `-mode prepare`,
then `-mode author -model gpt-6-luna -effort low` (or the recorded Terra/Sol
model IDs and high effort), followed by `-mode report`. `-out` must be beneath
the private working root; model workdirs must be beneath approved scratch.
Every author invocation is a fresh context, has a six-minute timeout, preserves
stdout and stderr separately, and refuses an existing draft directory. Inputs
come only from approved TRAIN starter packets joined to the frozen credited
registry, with source hash validation. No endpoint/model/resource management
is implemented. Local queued work remains a durable review packet, not a live job.

The report writes once too. For a subsequent cohort, choose a new `-out` path;
reuse prior drafts for review rather than reauthoring them. Do not promote any
row until current student length, expressive vocabulary, native EOS, independent
family review and ordinary contamination/contract qualification have passed.
No tokens or quality scores are imputed from whitespace word counts.
