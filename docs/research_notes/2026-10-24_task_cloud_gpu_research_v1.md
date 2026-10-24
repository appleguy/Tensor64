# Task: cloud GPU options and RunPod issues (web research, no spend, no accounts)
Ask: owner 10-24 "Can you do research on the Runpod issues and best practices? Or other services? Or reasonable price secure pods?"
Need: short report (<= 2 pages) at /Volumes/NVM/AI_Agent_Runtime/tmp/t64-training/cloud_research/REPORT.md (add README.md saying what the folder is), with source URL + access date per claim; mark unverified claims.
Our workload: 1 x 24 GB+ CUDA 12.8+ GPU (4090/3090/L4/A5000/A6000/RTX PRO class), jobs of 40 steps to 10 h, PyTorch 2.x training on ~1-10 GB of public text shards, checkpoints, SSH access; data is public-corpus text only; budget ~$40 total; want reproducible numerics across hosts.
Our RunPod Community experience (read first): .agents/skills/runpod-community-pods/SKILL.md (79 pods, many failures: no 22/tcp, slow image pulls, 3-5 MB/s hosts, cross-host numerics R3 fail top-1 0.9904).
Cover:
1. RunPod: known Community Cloud failure modes and fixes/best practices (image pull time, network volumes, templates, spot vs on-demand, Secure Cloud vs Community differences, reliability stats, support/refund policy, billing granularity and why account billing could exceed pod-price x time: volume/disk charges, stopped-pod disk fees).
2. RunPod Secure Cloud: current price per hour for RTX 4090, 3090, A5000, L4, A6000, RTX PRO 5000/6000, L40S, A100 40/80 (public pricing page).
3. Alternatives with hourly prices for the same classes: Vast.ai (verified/datacenter filter), Lambda, TensorDock, Hyperstack, Paperspace/DigitalOcean, CoreWeave, Crusoe, Modal/Together (serverless), Salad, FluidStack, Verda/DataCrunch, Hetzner/OVH GPU if relevant. Note per-second billing, minimum spend, SSH availability, egress/storage fees, KYC, data-center class (secure/tier-3 or marketplace).
4. Recommend: best $/reliability for (a) 40-step portability smokes, (b) 1-10 h single-GPU training runs. Give a ranked top 3 with price per hour, why, and the main risk of each.
Never create accounts, spend money, or enter keys. Web only.
