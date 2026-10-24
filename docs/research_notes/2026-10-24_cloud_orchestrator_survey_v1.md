# GPU cloud launch and orchestration survey

**Access date: 2026-10-24 (PDT).** Read-only web and public GitHub review; no account creation, credentials, installs, pod launches, or spend. The original two-page constraint applies to the decision brief below; the evidence/search log is a folded appendix. Stars and releases are point-in-time GitHub/PyPI snapshots. “Unverified” means the opened public sources did not prove the behavior for this exact job.

**Owner ask (verbatim):** “Rebuild your infrastructure from scratch if you find runpod projects or other helpful utilities to base it off of.” **Disposition:** keep the custom RunPod quality gates; use first-party CLI/plugin material selectively, because none provides the required crash-safe Pod lifetime.

## Decision brief

**Recommendation — keep the existing direct RunPod driver as the execution core.** [ANALYTIC; S09–S18, S25–S33] It already has the important custom gates: Community/Secure choice, 24 GB+ GPU and CUDA 12.8 floor, hourly and cumulative local caps, pinned image and command, host screening, SHA checks, logs/results, and a spend ledger. SkyPilot and dstack improve configuration and multi-cloud placement, but neither documents a provider-enforced deadline that survives losing the Mac/controller. runpodctl is a useful small CLI for status/log diagnostics; its wait timeout or Ctrl-C leaves the Pod billable. The RunPod SDK’s new task runtime is promising for ephemeral HTTP jobs, but it does not expose the required SSH host-screening path, has no default task timeout, and does not document Community selection.

**Strict requirement status:** none of the reviewed RunPod Pod tools proves guaranteed deletion after controller crash, network partition, or provider API failure. [ANALYTIC; S13–S18, S22–S29] RunPod SDK task runtime can self-delete after an explicit runtime deadline has reached it, but ordinary remote task calls have no default execution timeout; an active task is exempt from the idle watchdog. That is a useful conditional cleanup mechanism, not a general crash guarantee. [REPORTED; S01, S05–S08] The $80/hour RunPod account spend limit is account-wide, applies across resources, and may increase; it is not this job’s dollar cap. [REPORTED; S15]

**Ranked recommendation and first integration step**

1. **Keep the bespoke driver** for RunPod’s SSH and host-quality gates. First, extract one cleanup boundary in the existing driver: journal a unique Pod name and hard deadline before create; persist every returned Pod ID; make every exit path call idempotent terminate-and-poll until the API says “Pod not found.” Q16 already has retry-and-absence verification; the other two drivers call delete directly. Then test create-uncertain, API-error, Ctrl-C, and dropped-client cases with a fake API. **This improves recoverability but does not satisfy the Mac-crash guarantee.** Before any long run under a literal no-orphan requirement, require a provider-side max-lifetime or an independent reaper on a separate always-on host; no reviewed upstream offered a documented complete guarantee.
2. **Use runpodctl only as an optional diagnostics/file/log helper** if it reduces maintenance. Its 13.4 MB Darwin arm64 release is easy to install, but its documented wait timeout/interruption explicitly leaves the Pod running and billable. Do not replace cleanup logic with it. [REPORTED; S13–S14]
3. **Consider RunPod SDK 2.0 task only if SSH and Community are no longer required.** Its app task provisions one ephemeral Pod per call and terminates on normal completion; task network volumes are supported. But exact cloud tier and SSH are not exposed in the task interface, and a missing execution timeout can leave active work running after the client disappears. [REPORTED; S01–S08]
4. **Use SkyPilot or dstack only if repeatable multi-cloud workflows justify their larger controller/configuration surface.** Neither is a no-orphan watchdog. SkyPilot expressly retains a cluster after provisioning, file sync, or setup errors for debugging. dstack task duration excludes provisioning and image pulls. [REPORTED; S20–S29]
5. **Modal is the strongest SSH-free alternative for caller-loss cancellation**, using synchronous Function.remote; its docs say these invocations cancel within two minutes after the caller hangs up. Async spawn continues after caller exit. Modal still lacks SSH, and its budget control is workspace/environment monthly, not a per-job dollar cap. [REPORTED; S36–S40]

<details>
<summary>Detailed tool-by-tool review, keepers, limits, and open questions</summary>

### Candidate fit

| Candidate; maturity snapshot | RunPod support, lifecycle and spend | macOS arm64 weight; smallest 40-step proof |
|---|---|---|
| **Direct RunPod API + current driver** | [REPORTED; S13, S15–S18] Secure and Community Pods, SSH when the host has a public port, and Secure-only Network Volumes. No documented Pod TTL or per-job hard spend cap; local ledger/cap only. [ANALYTIC] Best fit for custom host checks, still cannot guarantee Mac-crash cleanup. | Existing implementation. [ANALYTIC] Add cleanup journal/reaper contract tests, then a single authorized 40-step smoke with forced errors and independent deletion verification. |
| **runpodctl** — 460 stars; v3.0.1, Oct 15; open-issue count not verified [S12–S14, S49–S50, S54] | [REPORTED; S13–S14] Secure/Community Pod CRUD, SSH, logs, file transfer, volume flags. Community public SSH is host-dependent. CLI wait timeout or Ctrl-C does not delete; no job cap or job ledger. Surfaced #179 and #309 are both closed; #179 concerns SSH user assumptions and #309 model-repository upload, not Pod file transfer [S49–S50]. | [REPORTED; S12, S54] Darwin arm64 binary, about 13.4 MB. [ANALYTIC] Use create/wait, logs, send/receive, then terminate; inject Ctrl-C to confirm the CLI is not the cleanup boundary. |
| **RunPod Python SDK / Apps task** — 317 stars; stable v1.12.0 (Aug 10); 2.0.0rc2 (Oct 20); 60 open issues [S02–S05, S09–S11, S48] | [REPORTED; S01, S05–S09] One ephemeral Pod per task; custom runtime image and task network volume are available. Remote/wait has no default execution timeout; the runtime watchdog cleans idle tasks and tasks with an explicit timeout, but active work is exempt until its deadline. No provider per-job spend cap or durable per-job ledger is documented. SDK task interface exposes no SSH or Secure/Community selector. Network Volumes are Secure-only [S16]. Open #507 reports incomplete GraphQL Pod launch configuration [S48]. | [REPORTED; S04] Small pure-Python wheel, Python 3.10+. [HYPOTHESIS] Likely light on arm64, but not tested here. [ANALYTIC] Run the pinned image and 40 steps, write logs/results to a mounted volume, and force timeout/client loss; it still cannot prove SSH-based screening. |
| **SkyPilot** — 10.7k stars; v0.14.1 (Oct 19); 138 open project issues [S19–S24] | [REPORTED; S20–S23] RunPod Secure and Community adapter; SSH workflow; YAML setup/run/file_mounts, hourly instance filter and autodown; Network Volume behavior unverified. No per-job cumulative dollar ledger. --down tears down after jobs finish, but provisioning/sync/setup errors intentionally retain the cluster. No RunPod-specific bug count verified; open #9733 is a Vast GPU mismatch. | [HYPOTHESIS] Heavy Python/cloud dependency set; arm64 install weight unverified. [ANALYTIC] Run 40 steps with hashed file_mounts, then fail setup and kill controller; inspect resource state and charges. |
| **dstack** — 2.3k stars; v0.22.5 (Oct 22) [S25–S28, S55] | [REPORTED; S26–S28] RunPod Secure by default, Community opt-in; RunPod Network Volumes; requires a reachable SSH path; hourly max_price and task max_duration. Duration excludes provisioning/image pull; no total-dollar job cap. Controller-crash cleanup and RunPod-specific open bugs unverified. | [HYPOTHESIS] CLI plus server/fleet is heavier than runpodctl; Mac arm64 not verified. [ANALYTIC] Submit the 40-step job with a short max_duration, hash transfer, kill client/controller, and inspect Pod/volume state. |
| **RunPod Flash, Hub/templates, official PyTorch containers** — Flash 189 stars, v1.20.1 (Oct 9); containers repo maturity not captured [S17–S18, S30] | [REPORTED; S01, S17–S18] Flash is now included in the SDK; serverless/template/image paths are useful for workloads, not host SSH screening or Pod teardown. Templates are image/config catalog entries, not lifecycle managers. No provider per-job cap or ledger. RunPod-specific open-issue count for Flash/templates not verified. | [ANALYTIC] No Mac install for templates; use the official image/Dockerfiles. On a real Pod, test exact torch/cu128 pin, CUDA matmul, data hash and 40 steps. |
| **RunPod official plugin/MCP golden paths** — 46 stars; 2 open repo issues; no tagged release captured [S53] | [REPORTED; S53] Bundles hosted MCP, CLI/Flash skills, and worked golden paths; it is an agent interface to RunPod control-plane tools, not an independent watchdog, provider-side spend cap, or per-job ledger. | [HYPOTHESIS] Node-based npx install should work on arm64; not tested. [ANALYTIC] Without credentials, inspect generated plan only; after authorization, run a single documented Pod flow and prove external cleanup separately. |
| **RunPod Terraform provider** — 6 stars; no tagged release surfaced [S31] | [REPORTED; S31] Provisioning/state management only; no job timeout, crash janitor, per-job budget, data transfer or host health gate documented. Integrated SSH and Network Volume behavior, and open RunPod bug count, unverified. | [ANALYTIC] Terraform/provider setup is extra weight. Small test: interrupt apply/destroy and see whether an independently available state holder can remove the Pod. Low fit. |
| **Vast CLI/SDK** — 224 stars; v1.8.2 (Sep 25) [S32–S33] | [REPORTED; S32–S33] Alternate marketplace, not RunPod; CLI supports create/SSH/transfer/destroy. No documented client-crash teardown or hard job budget. SkyPilot’s open #9733 concerns Vast offer/GPU mismatch. | [REPORTED; S32] macOS CLI install documented. [ANALYTIC] Filter an offer, run host/matmul gate, hash-copy data, run 40 steps, kill client and test destruction. |
| **Lambda Cloud / Hyperstack API** — vendor APIs, no applicable repo release metric [S34–S35] | [REPORTED; S34–S35] Create/list/terminate VM APIs, but not RunPod; no reviewed server-side per-job TTL or controller-loss cleanup. Per-job cap or ledger, billing details and SSH terms vary by provider and were not verified. GitHub RunPod bug count is not applicable. | [ANALYTIC] Thin HTTPS/SSH client. Prove create, SSH, hash transfer, matmul, 40 steps, terminate and independent absence; requires provider account/authorization later. |
| **Modal** — 528 stars; PyPI 1.6.2 (Oct 16); no GitHub release [S36–S40, S51–S52, S56] | [REPORTED; S37–S40, S51] Managed GPU functions, no SSH; L40S 48 GB GPU option. Timeout is per attempt (up to 24 h); monthly workspace/environment budget, not job-specific or a per-job ledger. Synchronous remote cancels after caller hangs up; async spawn survives. RunPod-specific open bugs are not applicable. | [REPORTED; S52] Universal 1.1 MB Python wheel; Python 3.10–3.15. [HYPOTHESIS] Dependencies should be manageable on arm64; not installed. [ANALYTIC] One synchronous 40-step call with custom pinned image, CUDA matmul, volume transfer/hash, zero retries, caller termination and spend reconciliation. |
| **Ray Jobs / Anyscale** — Ray 44.1k stars; v2.59.0 (Oct 2) [S41–S43, S57] | [REPORTED; S41–S43] Ray Jobs uploads code, streams logs, reports/stops jobs on an existing cluster; jobs persist after submitter disconnect and end with cluster. It does not provision/delete the RunPod cluster or cap its spend. Anyscale’s RunPod one-job lifecycle was not found. RunPod-specific open bugs are not applicable. | [ANALYTIC] Heavy control plane for a single GPU. Test only if a Ray cluster is independently managed: 40-step submit, disconnect, inspect job/cluster and external teardown. |
| **Axolotl / lm-evaluation-harness** — Axolotl 12.6k stars, v0.21.0 (Oct 16); lm-eval 14.3k stars, v0.4.13 (Aug 31) [S44–S47] | [REPORTED; S44–S47] Workload/evaluation software, not a cloud lifecycle manager. Axolotl docs include cloud recipes; neither handles RunPod Pod deletion or spend caps. RunPod-specific open bugs are not applicable. | [ANALYTIC] Heavy CUDA/Python stack belongs inside the GPU image. Test as the 40-step payload under the chosen lifecycle manager; neither replaces the driver. |

### What the current drivers must keep

[REPORTED from repository source; q16_train_smoke_pod.py lines 33–41, 51–67, 74–87, 152–207, 247–270, 295–405; community_watcher.py lines 56–78, 191–211, 254–340; q9b_cache_pod.py lines 33–67, 207–230, 269–369.]

Keep: explicit authorization and dry-run; 24 GB+ GPU/CUDA 12.8/price/cloud filters; pinned image and exact 40-step command; source-closure bundle and data SHA manifests; remote and return hash verification; direct SSH and image-pull deadline; host identity, egress/fingerprint history, cooldown and real CUDA matmul; progress and system/container logs; checkpoint/result download and validation; per-run and cumulative spend ledger; delete plus polling until confirmed absence. Q16’s local checks are $1/hour, 3 hours per Pod, $6 total; these are not provider limits. Q16 retries deletion and polls for Pod absence. The watcher and q9b paths call delete in finally but do not verify disappearance. SIGTERM-to-finally helps q9b, but cannot cover SIGKILL, Mac crash, lost response, or API outage.

## What not to do

- Do not treat RunPod’s account-wide $80/hour default as a per-job cap.
- Do not treat runpodctl wait timeout, Ctrl-C, a Pod’s “terminated” status, or local finally as proof the Pod is gone. Poll until “Pod not found.”
- Do not depend on --stop-after/--terminate-after: the official RunPod plugin says these flags were never enforced/removed; the pod-reference page has stale contradictory material.
- Do not assume SSH is available on Community, or that runtimeStatus running means a port is reachable.
- Do not use a Network Volume on Community or assume it synchronizes across data centers.
- Do not rely on SkyPilot --down for provisioning/sync/setup failures.
- Do not use dstack max_duration as a full wall-clock/cost bound; provisioning and image pull are excluded.
- Do not use RunPod SDK @app.task when host SSH, Community placement, or a default hard timeout is mandatory.
- Do not use Modal async spawn for caller-loss cancellation; do not expect its monthly budget to be a job cap.
- Do not use Terraform, Ray Jobs, Axolotl, or lm-eval as a one-Pod lifecycle watchdog.

## What changed in 2025–2026

[REPORTED; S02–S11, S12–S14, S19, S24–S30, S36–S47.] In 2025, issue #179 reported a hard-coded SSH user; it was closed in Feb 2026 after maintainers explained that the API does not expose arbitrary container users. This is a closed interface limitation, not an open bug [S49]. RunPod’s Python SDK 2.0 Apps API entered beta in October 2026, with one ephemeral Pod per @app.task call; its SDK/runtime now ship separately, and runtime code includes an idle watchdog plus explicitly requested execution deadlines. The task timeout still is not automatic by default. RunPod CLI v3.0.1 (Oct 15) exposes richer Pod runtime states/logging and arm64 downloads, while its documented wait interruption still leaves the Pod billable; current CLI/plugin material conflicts with stale timer-flag docs. SkyPilot v0.14.1 (Oct 19), dstack v0.22.5 (Oct 22), and Flash v1.20.1 (Oct 9) are recent releases. SkyPilot’s current --down documentation spells out setup-failure retention; dstack’s task reference spells out the provisioning/pull exclusion. Modal documents caller-loss semantics directly: sync remote calls cancel within two minutes, async calls continue.

## Open questions

- Does RunPod have a supported server-side maximum lifetime for ordinary Secure or Community Pods that is absent from the reviewed REST/CLI references? **Unverified.**
- Can the SDK task API set a deadline before provisioning begins, expose SSH/host identity, and select Community? Current public task interface did not show these; SDK remains beta. **Unverified.**
- What provider/external service can own a durable reaper independently of this Mac, and what is its failure model when RunPod’s API is down? **Unresolved; no account or launch was attempted.**
- Do current provider prices, image pull times, and 24 GB+ stock satisfy the requested $/hour cap? **Unverified by design; no account/catalog query or spend.**

</details>

<details>
<summary>Primary-source table and search log (57 distinct sources opened; accessed 2026-10-24 unless noted)</summary>

Each row records an opened primary source and a locator (section, file path, lines, release tag, or issue number). SkyPilot CLI/YAML pages returned 429 in the web reader; I fetched the official HTML with curl and inspected the lines shown. RunPod Python/runtime source files were inspected via raw GitHub curl after web-reader cache misses. Repository stars/open-issue counts are observed snapshots, not popularity judgments.

| ID | Opened primary source and locator | Claim supported [REPORTED] |
|---|---|---|
| S01 | [RunPod Python SDK overview](https://docs.runpod.io/sdk/overview), lines 208–216, 257–260, 328, 350–363; accessed 2026-10-24 | Python floor; task is ephemeral Pod; no default remote/wait timeout; task volume support. |
| S02 | [RunPod Python SDK PR #534](https://github.com/runpod/runpod-python/pull/534), merged Oct 5, 2026; accessed 2026-10-24 | SDK 2.0 Apps API merged; RC task implementation. |
| S03 | [RunPod Python releases](https://github.com/runpod/runpod-python/releases), v1.12.0 Aug 10, 2026; accessed 2026-10-24 | Stable release snapshot. |
| S04 | [RunPod package 2.0.0rc2](https://pypi.org/project/runpod/2.0.0rc2/), files/requirements; accessed 2026-10-24 | RC date; Python wheel size and compatibility. |
| S05 | [SDK runtime documentation](https://docs.runpod.io/sdk/runtime), runtime lifecycle section; accessed 2026-10-24 | Runtime image/release separation. |
| S06 | [SDK runtime repository](https://github.com/runpod-workers/sdk-runtime), README lines 213–245; accessed 2026-10-24 | Runtime image and watchdog behavior overview. |
| S07 | [Runtime task runner source](https://github.com/runpod-workers/sdk-runtime/blob/main/src/runpod_sdk_runtime/task/runner.py), lines 38–172; accessed 2026-10-24 via raw source | Active-task idle exemption, deadline watchdog, self-termination requirements/retries. |
| S08 | [SDK task implementation](https://github.com/runpod/runpod-python/blob/main/runpod/apps/tasks.py), lines 1–8, create/wait/finally paths; accessed 2026-10-24 via raw source | Ephemeral create, HTTP readiness, wait/cancel/cleanup behavior. |
| S09 | [SDK task target source](https://github.com/runpod/runpod-python/blob/main/runpod/apps/targets.py), TaskTarget.invoke and TaskJob.wait; accessed 2026-10-24 via raw source | Default timeout none; caller wait timeout flow. |
| S10 | [SDK app decorator source](https://github.com/runpod/runpod-python/blob/main/runpod/apps/app.py), task decorator signature; accessed 2026-10-24 via raw source | No task cloud-type/timeout decorator option. |
| S11 | [SDK resource spec source](https://github.com/runpod/runpod-python/blob/main/runpod/apps/spec.py), ResourceSpec; accessed 2026-10-24 via raw source | Image/datacenter fields; no cloud field. |
| S12 | [runpodctl repository](https://github.com/runpod/runpodctl), README, release assets and repo counters; accessed 2026-10-24 | 460 stars; Darwin arm64 asset; current CLI features. |
| S13 | [runpodctl Pod reference](https://docs.runpod.io/runpodctl/reference/runpodctl-pod), create wait, community, runtimeStatus and deletion sections; accessed 2026-10-24 | SSH banner semantics; Community public-IP caveat; error may still bill; Pod not found confirmation. |
| S14 | [Official RunPod runpodctl plugin guidance](https://github.com/runpod/runpod-plugins-official/blob/main/plugins/runpod/skills/runpodctl/SKILL.md), timeout/interruption and timer flag sections; accessed 2026-10-24 | Timeout/Ctrl-C leave billable Pod; stale/removed timer flags. |
| S15 | [RunPod billing source](https://github.com/runpod/docs/blob/main/accounts-billing/billing.mdx), spend limit section; accessed 2026-10-24 | Default $80/hour account limit and automatic increases. |
| S16 | [RunPod Network Volumes](https://docs.runpod.io/storage/network-volumes), cloud-type and data-center sections; accessed 2026-10-24 | Secure-only Pod network volumes; single data-center placement. |
| S17 | [RunPod templates overview](https://docs.runpod.io/pods/templates/overview), template types; accessed 2026-10-24 | Templates are image/config catalog. |
| S18 | [Official RunPod containers repository](https://github.com/runpod/containers), Dockerfile/template lines 249–255; accessed 2026-10-24 | Official image build sources and CUDA/PyTorch base alignment. |
| S19 | [SkyPilot repository](https://github.com/skypilot-org/skypilot), repository counters; accessed 2026-10-24 | 10.7k stars and 138 open project issues snapshot. |
| S20 | [SkyPilot RunPod adapter](https://github.com/skypilot-org/skypilot/blob/master/sky/provision/runpod/utils.py), cloud enum and adapter; accessed 2026-10-24 | Secure/Community RunPod enum/default. |
| S21 | [SkyPilot CLI reference](https://docs.skypilot.co/en/latest/reference/cli.html), --down lines 991–994 and autostop lines 967–981; accessed 2026-10-24 via curl after web 429 | Cleanup after jobs; setup/provisioning exception. |
| S22 | [SkyPilot YAML reference](https://docs.skypilot.co/en/latest/reference/yaml-spec.html), file_mounts lines 1619–1674; accessed 2026-10-24 via curl after web 429 | Local-to-remote files and setup/run configuration. |
| S23 | [SkyPilot issue #9733](https://github.com/skypilot-org/skypilot/issues/9733), open GPU mismatch issue; accessed 2026-10-24 | Issue concerns Vast, not RunPod. |
| S24 | [SkyPilot releases](https://github.com/skypilot-org/skypilot/releases), v0.14.1 Oct 19, 2026; accessed 2026-10-24 | Latest release snapshot. |
| S25 | [dstack repository](https://github.com/dstackai/dstack), repository counters; accessed 2026-10-24 | 2.3k stars snapshot. |
| S26 | [dstack backend documentation](https://dstack.ai/docs/concepts/backends/), RunPod Secure/Community sections; accessed 2026-10-24 | Secure default; Community opt-in. |
| S27 | [dstack task reference](https://dstack.ai/docs/reference/dstack.yml/task/), max_duration, stop_duration, max_price; accessed 2026-10-24 | Time/hourly caps and provisioning/pull exclusion. |
| S28 | [dstack volume documentation](https://dstack.ai/docs/concepts/volumes/), RunPod network-volume section; accessed 2026-10-24 | RunPod volume support. |
| S29 | [RunPod Flash repository](https://github.com/runpod/flash), README and repo counters; accessed 2026-10-24 | Flash framework role; 189 stars. |
| S30 | [RunPod Flash releases](https://github.com/runpod/flash/releases), v1.20.1 Oct 9, 2026; accessed 2026-10-24 | Latest Flash release snapshot. |
| S31 | [RunPod Terraform provider](https://github.com/runpod/terraform-provider-runpod), resource docs, repo counters and Releases; accessed 2026-10-24 | 6 stars; no tagged release surfaced; scope is provisioning. |
| S32 | [Vast CLI repository](https://github.com/vast-ai/vast-cli), install and create/SSH/destroy commands; accessed 2026-10-24 | macOS CLI and lifecycle surface; 224 stars. |
| S33 | [Vast CLI releases](https://github.com/vast-ai/vast-cli/releases), v1.8.2 Sep 25, 2026; accessed 2026-10-24 | Latest release snapshot. |
| S34 | [Lambda Cloud API](https://docs.lambda.ai/api/cloud), instance create/list/terminate endpoints; accessed 2026-10-24 | VM API scope. |
| S35 | [Hyperstack VM API](https://docs.hyperstack.cloud/docs/api-reference/virtual-machine/), create/list/delete/stop endpoints; accessed 2026-10-24 | VM API scope. |
| S36 | [Modal client repository](https://github.com/modal-labs/modal-client), repo counters; accessed 2026-10-24 | 528 stars; no GitHub release page entries. |
| S37 | [Modal timeouts](https://modal.com/docs/guide/timeouts), max attempt duration; accessed 2026-10-24 | Up to 24-hour function timeout and small overrun caveat. |
| S38 | [Modal budgets](https://modal.com/docs/guide/budgets), workspace/environment limits; accessed 2026-10-24 | Monthly budget scope. |
| S39 | [Modal volumes](https://modal.com/docs/guide/volumes), put/get and beta volume sections; accessed 2026-10-24 | Data transfer option. |
| S40 | [Modal invocation methods](https://modal.com/docs/guide/function-invocation-methods), lines 24–27, 46–48, 70–97; accessed 2026-10-24 | Sync calls cancel within two minutes after caller loss; async spawn persists. |
| S41 | [Ray Jobs REST API](https://docs.ray.io/en/latest/cluster/running-applications/job-submission/rest.html), submit/status/log/stop; accessed 2026-10-24 | Job control on an existing Ray head. |
| S42 | [Ray Jobs CLI quickstart](https://docs.ray.io/en/latest/cluster/running-applications/job-submission/quickstart.html), working-dir/logs/status/stop; accessed 2026-10-24 | Code upload and job handling. |
| S43 | [Ray Jobs overview](https://docs.ray.io/en/latest/cluster/running-applications/job-submission/index.html), job/cluster lifetime section; accessed 2026-10-24 | Job persists after submitter disconnect; cluster lifecycle owns termination. |
| S44 | [Axolotl repository](https://github.com/axolotl-ai-cloud/axolotl), project README and counters; accessed 2026-10-24 | Workload framework; 12.6k stars. |
| S45 | [Axolotl releases](https://github.com/axolotl-ai-cloud/axolotl/releases), v0.21.0 Oct 16, 2026; accessed 2026-10-24 | Latest release snapshot. |
| S46 | [lm-evaluation-harness repository](https://github.com/EleutherAI/lm-evaluation-harness), project README and counters; accessed 2026-10-24 | Evaluation framework; 14.3k stars. |
| S47 | [lm-eval releases](https://github.com/EleutherAI/lm-evaluation-harness/releases), v0.4.13 Aug 31, 2026; accessed 2026-10-24 | Latest release snapshot. |
| S48 | [RunPod Python issue #507](https://github.com/runpod/runpod-python/issues/507), open issue title/status; accessed 2026-10-24 | Reported GraphQL Pod launch configuration gap. |
| S49 | [runpodctl issue #179](https://github.com/runpod/runpodctl/issues/179), closed status and maintainer reply lines 128–197; accessed 2026-10-24 | SSH user API limitation; not an open bug. |
| S50 | [runpodctl issue #309](https://github.com/runpod/runpodctl/issues/309), closed status and issue body lines 127–175; accessed 2026-10-24 | Model-repository multipart upload report, not Pod file transfer; closure does not establish a fix. |
| S51 | [Modal GPU documentation](https://modal.com/docs/guide/gpu), supported GPU list lines 25–44 and L40S memory lines 54–56; accessed 2026-10-24 | 48 GB L40S option. |
| S52 | [Modal PyPI package](https://pypi.org/project/modal/), release files, Python versions, and release date lines 46–50, 74–90, 191–211; accessed 2026-10-24 | Version 1.6.2 date and universal wheel size. |
| S53 | [Official RunPod plugins repository](https://github.com/runpod/runpod-plugins-official), repo counters and README lines 120–140, 230–243; accessed 2026-10-24 | Stars/issues snapshot; hosted MCP, skills and golden paths. |
| S54 | [runpodctl releases](https://github.com/runpod/runpodctl/releases), list lines 136–145 and v3.0.1 release; accessed 2026-10-24 | Latest CLI release snapshot and asset. |
| S55 | [dstack releases](https://github.com/dstackai/dstack/releases), list lines 136–143 and 0.22.5 release; accessed 2026-10-24 | Latest dstack release snapshot. |
| S56 | [Modal GitHub releases](https://github.com/modal-labs/modal-client/releases), lines 128–137; accessed 2026-10-24 | Repository has no GitHub release entries. |
| S57 | [Ray releases](https://github.com/ray-project/ray/releases), release list and v2.59.0; accessed 2026-10-24 | Latest Ray release snapshot. |

**Search log:** 57 distinct primary URLs above were opened. GitHub project pages were used for maturity snapshots; official documentation/references and implementation source were used for behavior; no search-result abstracts or blog posts are used as evidence. SkyPilot CLI/YAML and raw SDK source cache misses were recovered with curl as noted above.

</details>

## Evidence labels and boundaries

- **REPORTED** means an upstream page, current source, release, or issue states it; source ID and locator are attached.
- **ANALYTIC** means the recommendation follows from comparing reported behavior to the stated smoke requirements.
- **HYPOTHESIS** means arm64 install weight or behavior was not proved by the opened sources.
- No provider price/stock was queried against an account. No integration test or cloud run was performed; “smallest proof” is a proposed test plan, not a result.
