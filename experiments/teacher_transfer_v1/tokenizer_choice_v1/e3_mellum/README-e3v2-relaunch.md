# E3 v2 relaunch

Only after the lead relays the BIOS-gate go: copy jobs 340/350 to the GPU0 queue's `held\`, and 341/351 to GPU1 `held\`; move each to `pending\` to start. Nothing has been staged.

First copy the committed trainer and the seven Python files listed in the job hash table, preserving their `experiments/...` paths, into `C:\Tensor64\e3v2-resume-code`. The existing pinned spec and dev scorer remain in `C:\Tensor64\e3v2-run-code`. The jobs verify the copied sources and existing spec before training; use the same source revision as the job. Outputs use new `C:\Tensor64\e3v2-relaunch-1996-{p16,c16}` directories. A runner restart resumes a checkpoint automatically; reconstruction retokenizes all consumed updates and may take substantial time. The old 3,500-document dev panel is biased and is not a confirmatory test set.
