# t64pod

Run one existing Tensor64 trainer arm, retain its checkpoints and hashed receipts
on NVM, and delete the exact job's pod and network volume. The command defaults
to read-only API access. **This burst seat has not launched any paid resource.**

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
This issue did not deploy or qualify a second host; Training must do that in its
own execution issue before running the paid command.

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
