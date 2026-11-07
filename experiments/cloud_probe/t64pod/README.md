# t64pod

Run budgeted Tensor64 training arms, arbitrary pinned-source experiment argv,
or OpenAI-compatible quantized inference on RunPod Secure Cloud. Retain
checkpoints and receipts on NVM; delete the job's pod and any network volume
with API confirmation. Mutations require explicit `--execute`.

The $100 account-wide cap includes all prior consumption through November 30.
The old $30 run sheet and the budgetctl incremental-only accounting are superseded
for this launcher. Reused patterns are budgetctl's integer microdollars and OS
admission lock, and `ops/pod_lifecycle.py`'s intent-before-create, deadline,
name-based recovery and API-confirmed deletion. No training code was copied or
changed; the pod runs `experiments.t64_quality.train_t64cs` from a Git archive of
the pinned source commit.

## Build and verify

From this directory on the **verified M2 Ultra Mac Pro**:

```sh
mkdir -p /Volumes/NVM/Tensor64-Private/working/t64pod/bin/mac-m2-ultra
env GOARM64=v8.5 CGO_ENABLED=0 go build -trimpath -ldflags=-w \
  -o /Volumes/NVM/Tensor64-Private/working/t64pod/bin/mac-m2-ultra/t64pod .
go vet ./...
go test -race -count=1 ./...
```

Use the shared native hardware build policy for another execution host; detect
its hardware and compile there with its supported Go target. Source is portable;
the installed binary is specific to its destination. Go's standard-library
runtime feature detection is retained. `zkit/atomicfile` is reused through the
canonical sibling checkout, with no external dependencies downloaded.

## Reproduce the no-spend quote

```sh
go run . quote --arm g2b-quote.json --measurements measurements.json \
  --output evidence/quote.json
```

This authenticates using the existing `api_key` file under
`/Volumes/NVM/AI_Agent_Runtime/state/runpod/`. The key is never returned in output,
subprocess arguments, receipts or provider error bodies. A missing key is the
owner-gated **Runpod API key** blocker; do not paste a key into an issue.

The first provider operation reads **100 yearly billing buckets**, covering all
historical account consumption rather than the API's default 30-day window.
It verifies the echoed query window, record count and totals, and appends a
reconciliation event to `t64pod-ledger.jsonl` in that same state directory.
Historical local `*_spend.json` files overlap and undercount actual billing;
they are preserved and are not added together or used instead of provider spend.
Any active pod, stopped pod, network volume, global volume, or unresolved ledger
reservation blocks admission. Pagination is followed; malformed responses fail.

The included quote models a **3B-position, SCO-869-shaped UNCLEAN arm**: four
training hours plus 30 minutes setup, 15 minutes transfer, five minutes teardown
and one minute watchdog startup. It is a cost envelope. The final G2-B SFT
recipe, source pin and transfer-qualified data must be supplied by Training.
The recorded authenticated quote is **$5.895667** against historical spend of
**$7.860638**, leaving **$92.139362 before this quote**. Quoting reserves no money
and creates no resource. GPU price and availability are re-read on every run.
Disk/volume rates and egress/fee bounds in the example remain planning inputs;
they are not an account-verified all-in offer.

`measurements.json` records the actual 4090 L255 result, 327,900 training
positions/sec. H100's published local figure is only a projection and is
ineligible. A newly measured H100 row can compete on quoted GPU dollars per
training position, using an exact GPU SKU and source evidence. An unavailable
SKU cannot win. This throughput proxy does not establish G2-B speed or quality.

## Prepare the real arm

Make a private copy of `g2b-quote.json` under the NVM Runpod state directory.
Training supplies the final preregistered trainer arguments, measured-position
budget, wall-clock envelope and verified all-in fee/rate bounds. Set
`cost_terms_verified: true` only after verifying the referenced account terms;
the template is deliberately unable to launch. Keep `label: UNCLEAN` and the
actual residual list. Do not include lockbox files or use them in training or
scoring.

Each input file has an absolute local `path`, a relative `destination`, a SHA-256
and a role. Include **every tokenizer file, token bin and required manifest**:

```json
{
  "path": "/Volumes/NVM/Tensor64-Private/path/to/tokenizer.json",
  "destination": "tokenizer/tokenizer.json",
  "sha256": "filled by pin",
  "role": "tokenizer"
}
```

Destinations must be beneath `tokenizer/` or `data/`. Allowed roles are
`tokenizer`, `train`, `validation`, `metadata`. `lockbox` is refused. Trainer
arguments are literal argv values, without a shell command. The launcher pins
`--data-dir /workspace/t64/data`, `--tokenizer /workspace/t64/tokenizer`, and
`--save-dir /workspace/t64/results`; omit those flags from `trainer_args`.
Other data-root arguments, when required by the final existing trainer recipe,
must refer to staged paths under `/workspace/t64/data`.

Freeze the source commit and input bytes locally, then verify the no-spend quote:

```sh
go run . pin \
  --arm /Volumes/NVM/AI_Agent_Runtime/state/runpod/g2b-input.json \
  --output /Volumes/NVM/AI_Agent_Runtime/state/runpod/g2b-pinned.json
go run . quote \
  --arm /Volumes/NVM/AI_Agent_Runtime/state/runpod/g2b-pinned.json \
  --measurements measurements.json --verify-inputs
```

`source_sha: HEAD` is accepted by `pin`; its output contains a full commit SHA
and full input hashes. Dirty working files are excluded by `git archive`.
The files are hashed again before staging and checked with `sha256sum` on the
pod before extraction/training. Keep any scientific data-transfer restrictions
in the training issue's scope; the launcher does not establish transfer rights.

## Exact launch command (Tensor64 Training's own issue only)

Runpod has **no backend-enforced pod lifetime**. The removed runpodctl
`--stop-after`/`--terminate-after` flags are not used. Before launch, an authorized
operator starts the following command on a **different reliable host**, compiled
for that host, with access to the existing authorized Runpod state and credential:

```sh
t64pod watch \
  --arm /Volumes/NVM/AI_Agent_Runtime/state/runpod/g2b-pinned.json \
  --job g2b-arm-a --execute
```

The watcher uses the arm's full wall envelope plus one startup minute. It writes
an atomic heartbeat under the shared state directory. Start the launch command
within that minute; if missed, restart the watcher before creating any resources.
The watcher begins deletion at the start of the teardown allowance, repeatedly
sweeps exact job names through the deadline (including late ambiguous creates),
and verifies absence through the API. A watcher on the launching host is refused.
The launcher monitors heartbeat freshness and cancels work if it becomes stale.
WRX80 is now qualified as the independent watcher host. Its Windows/Zen 3
binary uses the already-mounted `N:` RunPod state and its existing credential;
no second API key is copied. Windows ledger admission deliberately fails closed.

From this directory, the exact one-arm launch command is:

```sh
/Volumes/NVM/Tensor64-Private/working/t64pod/bin/mac-m2-ultra/t64pod run \
  --arm /Volumes/NVM/AI_Agent_Runtime/state/runpod/g2b-pinned.json \
  --measurements measurements.json --job g2b-arm-a --execute
```

It reconciles billing again, rejects commitments above $100, alarms at $80,
reserves the full worst-case envelope **before create**, creates a STANDARD
network volume and one Secure Cloud GPU pod, stages the pinned source and inputs,
streams trainer output, pulls results, hashes them, and deletes both resources.
The actual pod rate must not exceed the fresh catalog rate. SSH uses the existing
`probe_ed25519` key and host-key verification with `accept-new`; known-host
mismatches fail. No account keys or account SSH settings are changed.

Results go to `/Volumes/NVM/Tensor64-Private/working/t64pod/<job>/`: pinned arm,
quote, streamed log, transferred results archive, extracted checkpoints/logs,
SHA-256 map and final cleanup receipt. Archive extraction rejects traversal,
symlinks and duplicate files. A trainer or transfer failure still attempts
teardown and records failure. API failures preserve the reservation. Creates
are never retried after an ambiguous response.

## Recovery and accounting limits

After a failed/ambiguous launch, inspect the journal and exact owned resources.
The reservation remains protected until its watchdog deadline. After that
deadline, recover with:

```sh
go run . reap --job g2b-arm-a --execute
```

Only resources named exactly `t64pod-g2b-arm-a` can be deleted by this command.
Other account resources are left intact and block new launches until their own
owner reconciles them. Never reuse a job name. Never truncate/edit the ledger;
a torn tail is an explicit reconciliation incident. The ledger holds one
nonblocking OS lock across admission and execution, refusing concurrent launchers.

After verified teardown the ledger conservatively consumes the **full reserved
envelope**, even if delayed provider charges are lower. Later billing refreshes
can increase spend but never make these protected dollars available twice. This
can leave budget unused; it cannot silently expand the authorization. Quoted
egress and fees are explicit bounds, not unlimited allowances.

**Guarantee boundary:** quote refusal and the local reservation cap are
deterministic. Launcher plus independent watchdog enforce deadlines while at
least one host can reach Runpod. They cannot enforce an absolute account bill
when Runpod is unreachable from both hosts, bills arrive late above the declared
bounds, or another account actor spends outside this ledger. No provider hard
spending ceiling or crash-independent deletion has been live-qualified here.
Do not describe this as an unconditional provider-enforced $100 guarantee or a
qualified paid launch. A real launch needs the independent watchdog and current
account cost terms verified by Training. No top-up is performed by this tool.

## GPU preferences, experiment argv, and inference (owner RunPod ask)

The optional `gpu_preferences` arm field is an ordered list of **RunPod catalog IDs**
(e.g. `["NVIDIA GeForce RTX 4090","NVIDIA L40S","NVIDIA GeForce RTX 5090"]`).
The command uses the catalog price and bounded wall-clock to price an
unmeasured SKU. Matched, measured training throughput still wins the training
ranking; projections do not count as measurements. It refreshes the live catalog
before creation, tries alternate data centers and GPUs after definitive create
rejections only, and **never retries an ambiguous POST**. The worst-case ledger
reservation includes the *most expensive configured choice*, even if temporarily
unavailable. `max_job_usd` is an optional second, stricter per-job ceiling.

Three arm `kind` values use the same provider, microdollar ledger and watcher:

- `train` (legacy default): fixed `experiments.t64_quality.train_t64cs`
  with pinned `trainer_args`, required train bins and tokenizer.
- `experiment`: `command` is an array of literal argv, such as
  `["python","-u","-m","experiments.some_module","--seed","1"]`. It runs
  from the pinned source archive after the same SHA-256-verified asset staging,
  logging and result return. Use `python -m` for importable packages or
  `python path/to/script.py` relative to the archive. No shell input is evaluated.
- `serve`: published Hugging Face **quantization**, no source archive or
  data asset. Use official `vllm/vllm-openai:v...` with a prequantized
  `AWQ`/`GPTQ` repo, or `ghcr.io/ggml-org/llama.cpp:server-cuda` with
  a `GGUF` repo and explicit `gguf_quant` (e.g. `Q4_K_M`). **Never fall
  back to BF16**. The pod exposes `8000/http` through RunPod HTTPS.
  A per-job server token is saved in the NVM result directory mode 0600;
  the launcher prints the OpenAI-compatible `https://POD-ID-8000.proxy.runpod.net/v1`
  base URL and token-file path after a successful `/v1/chat/completions` probe.
  Use `stop` to delete the pod immediately. Serve uses *no network volume*.

For a training arm, create and pin a JSON manifest with `kind:"train"`,
`gpu_preferences`, positive `training_positions`, verified cost terms,
and all train/tokenizer assets. For a one-off experiment, set
`kind:"experiment"`, `training_positions:0`, `command:[...]`,
`gpu_preferences`, and optional hashed assets. Keep the PyTorch stock
image and the whole time/cost envelope in either case. Then run on the Mac:

```sh
cd /Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/cloud_probe/t64pod
T=/Volumes/NVM/Tensor64-Private/working/t64pod/bin/mac-m2-ultra/t64pod
S=/Volumes/NVM/AI_Agent_Runtime/state/runpod
"$T" pin --arm "$S/my-arm-input.json" --output "$S/my-arm-pinned.json"
"$T" quote --arm "$S/my-arm-pinned.json" --measurements measurements.json --verify-inputs
# Start the WRX80 watcher below, then within 60 seconds:
"$T" run --arm "$S/my-arm-pinned.json" --measurements measurements.json --job my-job --execute
```

Run `pin` again before a new job only if source/assets changed; **never
reuse a job name**. Archive commit pinning excludes dirty checkout changes.
For an experiment use the same commands but a `kind:"experiment"` arm and
a literal `command` instead of `trainer_args`.

### Independent WRX80 watcher

WRX80 watcher binary: `E:\z-build\t64pod\t64pod.exe`, cross-compiled
`GOOS=windows GOARCH=amd64 GOAMD64=v3 CGO_ENABLED=0` for native Zen 3.
Source is the same Go module; the Windows build refuses canonical ledger
writes, running **only** `watch`. The existing `N:` share provides
`N:\AI_Agent_Runtime\state\runpod\api_key` without copying a key.
Always verify a new receipt `t64pod-watch-JOB.json` has host `WRX80`,
current heartbeat, and the correct deadline before launching on Mac.

On WRX80, from PowerShell 7 (use the Mac `wrxps` bridge with a **script**
staged under `/Volumes/NVM/AI_Agent_Runtime/tmp/`, not quoted SSH):

```powershell
$exe='E:\z-build\t64pod\t64pod.exe'
$state='N:\AI_Agent_Runtime\state\runpod'
$arm='N:\AI_Agent_Runtime\state\runpod\my-arm-pinned.json'
$job='my-job'
Start-Process -FilePath $exe -ArgumentList @(
  'watch','--arm',$arm,'--state',$state,'--job',$job,'--execute'
) -PassThru -RedirectStandardOutput 'E:\z-build\t64pod\watch.out' `
  -RedirectStandardError 'E:\z-build\t64pod\watch.err'
```

From Mac, transfer any rebuilt **non-secret** Windows executable with
`scp /Volumes/NVM/AI_Agent_Runtime/tmp/t64pod.exe wrx80:E:/z-build/t64pod/t64pod.exe`
(while no watcher is running). Check that `N:` is still accessible to the
detached WRX80 watcher. It publishes periodic atomic heartbeats and independently
reaps exact job names at the deadline, even if the launching Mac exits.

### Serve, stop, and reconcile a bill

A sample inference arm (fill the current catalog IDs and confirm live terms):

```json
{
  "name":"small-gguf-serve","kind":"serve","label":"SERVE",
  "train_seconds":430,"setup_seconds":480,
  "transfer_seconds":60,"teardown_seconds":170,
  "disk_gb":30,"volume_gb":0,
  "disk_usd_per_gb_month":"0.10","volume_usd_per_gb_month":"0.07",
  "egress_allowance_usd":"0.20","fees_allowance_usd":"0.20",
  "cost_terms_evidence":"runpod.io/pricing (verify against live terms)",
  "cost_terms_verified":true,"max_job_usd":"2",
  "gpu_preferences":["NVIDIA GeForce RTX 4090","NVIDIA L40S"],
  "image":"ghcr.io/ggml-org/llama.cpp:server-cuda",
  "serve_engine":"llama","hf_model":"bartowski/SmolLM2-360M-Instruct-GGUF",
  "gguf_quant":"Q4_K_M"
}
```

The example totals **20 minutes including 60s watcher startup allowance**.
Start the independent watcher with this arm and unique job name first. On Mac:

```sh
T=/Volumes/NVM/Tensor64-Private/working/t64pod/bin/mac-m2-ultra/t64pod
S=/Volumes/NVM/AI_Agent_Runtime/state/runpod
"$T" quote --arm "$S/my-serve.json" --measurements measurements.json --verify-inputs
"$T" serve --arm "$S/my-serve.json" --measurements measurements.json --job my-serve --execute
# On success, inspect URL and token-file path printed by serve.
"$T" stop --job my-serve --execute
# Run again after provider billing posts the charge:
"$T" bill --job my-serve --execute
```

`stop` requires an active journaled reservation. It deletes by exact owned
name and checks pod/volume absence through paginated APIs before closing the
reservation. `bill` reads RunPod `/v2/billing/pods` filtered to the pod ID,
validates per-pod totals, and appends `billed` to the same ledger once the
charge posts. Pending billing is reported as **pending**, not a fictional $0
cost. The original full reservation is retained in the ledger even after
recording actual billed dollars. Use `quote` for a full account inventory
check. No provider can guarantee an absolute cost ceiling if connectivity
to both launcher and watcher fails or bills arrive late.

### Paid smoke record

The single owner-approved smoke used the 4090 Secure pod
`p1-smoke-1107` (`u53cz6h8eg86ch`) with
`bartowski/SmolLM2-360M-Instruct-GGUF:Q4_K_M`, server CUDA, and the
RunPod HTTPS proxy. Authenticated `/v1/chat/completions` returned a
nonempty response. The pod was created at 18:37:34 UTC and deleted by
18:38:26 UTC, roughly 52 seconds, with no network volume created.
An explicit `stop` succeeded and the subsequent full-account inventory
returned **zero pods, zero network volumes and zero global volumes**.
The initial worst-case reservation was **$0.805001** under the $2
smoke ceiling. The real per-pod charge had not posted when queried; run
`bill --job p1-smoke-1107 --execute` to append it once available.
Receipt/checkpoint files are retained under
`/Volumes/NVM/Tensor64-Private/working/t64pod/p1-smoke-1107/`.
