# Tensor64 Runpod incremental budget gate

**Status:** deterministic, local, **source-only utility**, not connected to Runpod, not a pod launcher, and **not an independent pod reaper**. It was written for the owner's $100 new all-in Tensor64 Runpod authorization through **November 30, 2026**. Use with the active [SCO-299 policy](https://Scotts-Mac-Pro.local/SCO/issues/SCO-299#document-runpod-budget-and-gpu-selection-v1), qualified account billing reads and the existing `pod_lifecycle.py` journal/cleanup. Never mistake a green local budget test for billing access or a successful paid experiment.

**Guarantees under correct operator-provided input:** Micro-dollar integer accounting avoids floating-point rounding; advisory OS file lock serializes independent reservation writers; state writes use a 0600 temp file, fsync + atomic rename; new jobs cannot reuse IDs; new reservations fail if the last provider snapshot is >10 minutes old, the budget or available prepaid credits are insufficient, or a prior pod deadline is expired and unresolved; initial reservations cannot exceed the **$10 combined pilot subtotal** until an explicitly receipt-backed `promote`; subsequent jobs remain under **$100** and the Nov 30 campaign deadline. A pod reservation is not released until provider-confirmed deletion/no paid volume and a final amount are supplied. After a settlement, another **new authenticated balance read** is required before any further reservation, avoiding double-counting a balance that may already have been debited.

**Boundaries:** The tool does not authenticate the provider receipt SHA, fetch real current obligations, know whether auto-pay is on, create or delete a pod, or verify the contents of a scientific experiment. The operator/agent must do those things using its authorized provider connection. **Do not give the tool unverified numbers.** It never reads, stores or prints API tokens. It deliberately cannot increase the $100 cap without a new source version and explicit approved numeric amount. A pod created outside this system is an unaccounted risk; reconcile existing account resources before any start. This tool does not extend approval to upload private selection data or locked evaluation material.

## CLI (from this directory)

Build/test without a cloud account: `go test -count=1 -race ./...` or `go run . status --ledger /private/actual-live.json`.

**Only after a real fresh provider-authoritative, redacted receipt**, initialize one operational ledger under the task private workspace:

```sh
go run . init --ledger '/private/t64-runpod-2026/ledger-live.json' \
  --balance '52.139362' --pending '0' \
  --proof '<64-hex-provider-receipt-hash>' --at '<provider-read-UTC-RFC3339>'
```

A synthetic example value above is **not** evidence of a current account balance. This command fails if its path already exists. Keep the initial immutable ledger receipt and provider evidence separately. Pod activity, other account charges, storage and billing visibility must be checked **before** passing the amount.

After freezing an actual source-/privacy-qualified experiment and a worst-case all-in quote, reserve *before* pod creation:

```sh
go run . reserve --ledger '/private/t64-runpod-2026/ledger-live.json' \
  --job 't64-qual-001' --max-usd '5.00' \
  --deadline '2026-11-01T16:00:00Z' \
  --manifest-sha '<64-hex-verified-experiment-manifest-hash>'
```

Use the **existing** `pod_lifecycle.py record_intent` before provider create with the same unique pod name and UTC deadline. Immediately attach the resulting exact pod ID: `go run . attach --ledger ... --job 't64-qual-001' --pod '<id>'`. If create failed or timed out ambiguously, **do not retry create** until listing by name/ID confirms absence; only then use `cancel --verified-absent --proof <sha>`. For an actually running pod, use the existing idempotent `terminate_and_poll` plus provider pod/volume absence and settled charge receipts; then `close --job ... --actual-usd 'N.NNNNNN' --verified-absent --proof <sha>`. A canceled pending reservation and a closed running reservation have different semantic requirements. A verified final invoice above the reservation is an **overspend incident**; the tool rejects settlement to prevent hiding it, and manual audit is mandatory.

After any `close` or `cancel`, `status` shows `fresh_provider_read_required=true` and availability **zero**. Use `refresh --balance ... --pending ... --proof ... --at ...` with a new provider read; do not reuse the old snapshot. Once at least one pilot has a closed/billed/deleted receipt and independent scientific acceptance, `promote --job <completed-pilot> --proof <independent-science-receipt-SHA>` unlocks larger reservations, but never >$100 total.

## Crash-independent teardown: still separate work

The same source study found **a real Runpod CLI trap**: first-party `runpod/runpodctl` release **v2.12.0** removed `--stop-after` and `--terminate-after` because they were **never backend-enforced**. Older Runpod “golden-path” examples still mention them; do not adopt those commands as an actual dollar cap. The current Runpod documentation suggests an **in-container** `nohup sleep 2h; runpodctl stop pod $RUNPOD_POD_ID` as a secondary guard, but it only stops GPU billing (storage may persist) and may fail if the container fails. An **independent authenticated reaper on another host/service**, or a separately proven provider-side lifetime, remains mandatory for unattended paid starts. The existing Python `experiments/cloud_probe/ops/pod_lifecycle.py reap --live` can delete expired journaled pods using the existing restricted key, but it is manual until an authorized external scheduler and correct account binding are demonstrated. Never claim the Go ledger alone solves a crashed Mac or an uncontactable provider.

References: https://github.com/runpod/runpodctl/releases/tag/v2.12.0, https://github.com/runpod/runpod-plugins-official/blob/main/plugins/runpod/skills/runpodctl/SKILL.md, https://www.runpod.io/blog/manage-runpod-account-funding . This is a vendor-source interpretation, not a physical test of a currently deployed provider.

**Retention:** keep versioned source, tests and sanitized PASS receipts at least through the Nov 30 campaign and its cost reconciliation. Keep the actual operational ledger, provider receipts, recovered pod IDs and event journal private under the original owner-scoped task; never commit credentials or raw provider response bodies to the repository. Do not create another recurring pod monitor alongside an existing one.
