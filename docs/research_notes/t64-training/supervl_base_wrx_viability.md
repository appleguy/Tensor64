# Nemotron Super VL Base-BF16 on WRX: route viability

## Decision

**No viable, installed native-Windows WRX route is verified for the approved Base-BF16 test. Do not stage or run the 64-document score/top-32 writer on the current route.** This is a route and resource finding, not a model-quality result. The goal's shared performance/scoring set did not run; no per-document scores, writer throughput, or output-byte measurements exist.

The target is `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-Base-BF16`, revision `5d80455a9bf1305b898a1088f8824b02ba451c93`, tokenizer SHA-256 `d0432ad8b1c2984a2e2dca82e1933e3fd5628df6e95c51fba4c3ee9950dce299`.

## Route findings

| Route checked | Evidence | Result |
|---|---|---|
| Colibri at `127.0.0.1:19201` | Healthy and idle; `glm53.exe` / `coli serve` serves GLM Flash. | Not a Super VL loader. |
| Installed Windows llama.cpp b11846 | Build `0.7.0-dev`, commit `1a24df163`; source declares `NEMOTRON_H` and `NEMOTRON_H_MOE`, but not the checkpoint's `NemotronH_Omni_Reasoning_V3`. HF-to-GGUF converter has no `nemotron_h_omni`/`NemotronH` entry. | Unsupported for this checkpoint. |
| Installed Python 3.12 environment | `torch` present; `transformers`, `accelerate`, `safetensors`, and `vllm` absent. NVIDIA's documented Transformers path is not installed or validated. | No supported Base-BF16 loader verified. |
| WSL/vLLM | Native Windows is unsupported by official vLLM docs; a WSL route was not assessed or used. | Not an installed/validated route; do not infer readiness. |

## Resource, staging, and admission state

- WRX estimates about 215.25 GiB for routed experts in host RAM, versus 61.6 GiB free in the read-only host sample: an estimated shortfall of 153.7 GiB before runtime/workspace headroom. About 16.56 GiB of non-expert weights on one 24-GiB GPU would leave about 7.4 GiB before CUDA, cache, and activation allocation; that fit is not measured. These are estimates, not load measurements.
- The proposed `T:\z-scratch\t64q1\supervl_base_bf16_64doc\input\` destination is absent; T: had 380.6 GiB free, but destination write access was not tested. The exact model and tokenizer are not verified on WRX. The project has standing owner approval for Tensor64 uploads (`docs/USER_REQUIREMENTS.md`, section 0); this WRX assessment itself was explicitly read-only. Since the current route is unsupported and does not fit, no staging is needed for this no-go decision.
- The 64-document input proposal remains metadata-only and unstaged: Stage A clean manifest SHA-256 `8b1fb7e22343f5b45a6a0e7997a00ec49b14e667431213eb8408a90ef6a636ee`; companion `docs.jsonl` SHA-256 `f1d3e7f44ba935f26562b3f83ed1824c9f97ab534f5acad0f024226d23296e94`; panel sidecar SHA-256 `ec30b1456bf15ea632fe5d7c9223b49f5c3a6d329eeb9d3574294d63d6c9187a`.
- `pueue` was unavailable, so global queue ownership/admission is unverified. No Tensor64 trainer/scorer process was visible; Task Scheduler entries were Ready. GPU telemetry was sampled idle, with GLM still resident on GPU2. Dynamic GPU clocks do not prove stock defaults; DRAM/FCLK were not freshly read. The 15-minute WHEA sample contained six corrected Event 17 records and no other WHEA IDs; there was no scoring run.

## Evidence and next gate

WRX read-only evidence: `/Volumes/NVM/Research/wrx80-windows-tuning/evidence/supervl-base-route-preflight.md`, SHA-256 `ab872efa902583f261e6f7795050a317408ee349f45c9a12620ba14f861f07e2`. The associated route-assessment qitem closed `no-follow-on` with no staging, load, or score.

Reopen this test only if a supported Base-BF16 route is established on the host, a memory plan fits with runtime headroom, stock-clock state and global GPU admission are verified, and WRX admits the single shared run. Then stage the exact model/tokenizer and filtered input under the standing upload approval, verifying source and destination hashes. Do not substitute a quantized or tuned checkpoint or run a duplicate.
