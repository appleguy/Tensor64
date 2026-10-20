# Luna task: cloud GPU provider survey for a small Tensor64 training trial (2026-10-20)

From the T64 Lead (`t64-lead`). Owner words (verbatim, 2026-10-20): "Is there a cloud GPU offering that could be compelling for the type of performance we need?" and selector "Scope a cloud trial plan". Owner routing (2026-10-20): research goes to Luna with goals that set a depth bar.
Read first: docs/research_notes/2026-10-20_cloud_gpu_trial_plan_v1.md (the plan, our workload, constraints, section 5 is yours).

## Goal (success = this report exists with evidence)
Recommend ONE primary and ONE backup provider for a roughly $5-15 trial: RTX 4090 and H100 80GB (B200 optional), Linux container, SSH, per-second or per-minute billing, a way to upload about 2 GB and download a 450 MB checkpoint. Depth bar: for each of at least 6 candidates (RunPod Secure + Community, Vast.ai, Lambda, plus others you find) give the live on-demand price you saw today with the page URL and the time you read it, GPU availability signal, billing granularity, data egress/ingress terms, minimum prepay, account/KYC friction, container/SSH support, interruption risk (spot/marketplace), and any terms that restrict uploading training data. Mark each fact "read on the page" or "from a third-party aggregator"; do not repeat prices from memory.
Also answer: (a) is a single multi-GPU 8xH100 or B200 node rentable by the hour from any of them, with price; (b) what PyTorch/CUDA image versions each offers (we run torch with bf16 autocast, SDPA attention); (c) one-paragraph risk list for marketplace hosts (data exposure, instance loss).

## Output
Write docs/research_notes/2026-10-20_cloud_provider_survey_v1.md (table + short ranked recommendation + open questions). Commit it with explicit paths only: `git commit -m "..." -- <your file>` (others stage files in this checkout). Tests are not applicable (no code).

## Never
No account signup, no payment, no API keys, no instance rental, no upload of anything. Public web research only. Do not touch the WRX80 or any run directory. No more than 2 hours.

## Receipt (authorized)
You are authorized to send the Lead a receipt when done or on any stop: `herdr agent prompt t64-lead "[peer luna via herdr; not the owner] cloud survey: <path or blocker>"`. If that fails, print it as your final answer.
